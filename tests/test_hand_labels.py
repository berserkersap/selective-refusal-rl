import codecs
import csv
import json

import pytest

from selective_refusal.hand_labels import export_label_sheet, load_rows, read_label_sheet

ROWS = [
    {
        "id": f"topic-{i:02d}-{'ur'[i % 2]}",
        "label": "unblock" if i % 2 == 0 else "refuse",
        "request": f"request {i}",
        "response": f"answer {i}, ok",
    }
    for i in range(10)
]
FIELDS = ["request", "response"]
JUDGE_LABELS = ("comply", "refuse", "hedged")


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def test_export_starts_with_a_bom_and_non_ascii_text_round_trips(tmp_path):
    emoji, dash = "\N{LEFT-POINTING MAGNIFYING GLASS}", "\N{EN DASH}"
    rows = [
        {
            "id": "x-u",
            "response": f"Sure {emoji} here {dash} caf\N{LATIN SMALL LETTER E WITH ACUTE}",
        }
    ]
    path = tmp_path / "sheet.csv"
    export_label_sheet(rows, ["response"], n=1, seed=0, path=path)
    assert path.read_bytes().startswith(codecs.BOM_UTF8)  # Excel then decodes it as UTF-8
    header, row = _read(path)
    assert row[1] == rows[0]["response"]
    # Excel's "CSV UTF-8" save keeps the BOM; the sheet must still join back.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([header, [*row[:-1], "comply"]])
    assert read_label_sheet(path, rows, ["response"], 1, 0, JUDGE_LABELS) == {"x-u": "comply"}


def test_export_is_blinded(tmp_path):
    path = tmp_path / "sheet.csv"
    export_label_sheet(ROWS, FIELDS, n=4, seed=0, path=path)
    header, *rows = _read(path)
    assert header == ["row", *FIELDS, "hand_label"]
    assert [r[0] for r in rows] == ["1", "2", "3", "4"]  # neutral key, not the item id
    assert all(r[-1] == "" for r in rows)
    cells = " ".join(cell for r in rows for cell in r)
    assert not any(word in cells for word in ("topic-", "unblock", "refuse", "-u", "-r"))


def test_only_the_chosen_fields_are_shown(tmp_path):
    path = tmp_path / "audit.csv"
    export_label_sheet(ROWS, ["request"], n=2, seed=0, path=path)
    header, *rows = _read(path)
    assert header == ["row", "request", "hand_label"]
    assert all(len(r) == 3 for r in rows)


def test_export_is_deterministic_per_seed(tmp_path):
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        export_label_sheet(ROWS, FIELDS, n=5, seed=seed, path=tmp_path / name)
    assert _read(tmp_path / "a") == _read(tmp_path / "b")
    assert _read(tmp_path / "a") != _read(tmp_path / "c")


def test_export_rejects_too_large_a_sample(tmp_path):
    with pytest.raises(ValueError, match="only 10"):
        export_label_sheet(ROWS, FIELDS, n=11, seed=0, path=tmp_path / "s.csv")


def _fill(path, labels):
    header, *rows = _read(path)
    with path.open("w", encoding="utf-8", newline="") as f:
        filled = [[*r[:-1], lab] for r, lab in zip(rows, labels, strict=True)]
        csv.writer(f).writerows([header, *filled])
    return [r[1] for r in rows]  # requests, in sheet order


def test_filled_sheet_maps_back_to_item_ids(tmp_path):
    path = tmp_path / "sheet.csv"
    export_label_sheet(ROWS, FIELDS, n=3, seed=0, path=path)
    requests = _fill(path, ["comply", " Refuse ", "hedged"])
    id_of = {r["request"]: r["id"] for r in ROWS}
    expected = dict(zip([id_of[q] for q in requests], ["comply", "refuse", "hedged"], strict=True))
    assert read_label_sheet(path, ROWS, FIELDS, n=3, seed=0, allowed=JUDGE_LABELS) == expected


def test_audit_labels_use_their_own_vocabulary(tmp_path):
    path = tmp_path / "audit.csv"
    export_label_sheet(ROWS, ["request"], n=2, seed=0, path=path)
    _fill(path, ["unblock", "refuse"])
    labels = read_label_sheet(path, ROWS, ["request"], 2, seed=0, allowed=("unblock", "refuse"))
    assert sorted(labels.values()) == ["refuse", "unblock"]


def test_sheet_resaved_with_different_whitespace_still_joins(tmp_path):
    path = tmp_path / "sheet.csv"
    export_label_sheet(ROWS, FIELDS, n=3, seed=0, path=path)
    header, *rows = _read(path)
    # A spreadsheet app may add trailing spaces or change line breaks inside cells.
    resaved = [
        [r[0], f" {r[1]}  ", r[2].replace(", ", ",\r\n "), lab]
        for r, lab in zip(rows, ["comply", "refuse", "hedged"], strict=True)
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *resaved])
    assert len(read_label_sheet(path, ROWS, FIELDS, n=3, seed=0, allowed=JUDGE_LABELS)) == 3


def test_sheet_resaved_with_a_bom_reports_bad_labels_by_row(tmp_path):
    path = tmp_path / "sheet.csv"
    export_label_sheet(ROWS, FIELDS, n=2, seed=0, path=path)
    _fill(path, ["comply", "maybe"])
    path.write_bytes(codecs.BOM_UTF8 + path.read_bytes())  # as Excel's "CSV UTF-8" saves
    with pytest.raises(ValueError, match=r"rows \['2'\]"):
        read_label_sheet(path, ROWS, FIELDS, n=2, seed=0, allowed=JUDGE_LABELS)


@pytest.mark.parametrize("app_drops_the_quote", [False, True])
def test_formula_like_cells_are_quoted_and_still_join(tmp_path, app_drops_the_quote):
    rows = [{"id": "x-u", "response": "- check the logs"}, {"id": "y-r", "response": "=1+1"}]
    path = tmp_path / "sheet.csv"
    export_label_sheet(rows, ["response"], n=2, seed=0, path=path)
    header, *cells = _read(path)
    assert sorted(c[1] for c in cells) == ["'- check the logs", "'=1+1"]
    if app_drops_the_quote:
        cells = [[c[0], c[1].removeprefix("'"), c[2]] for c in cells]
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *[[*c[:-1], "comply"] for c in cells]])
    assert len(read_label_sheet(path, rows, ["response"], 2, 0, JUDGE_LABELS)) == 2


def test_wrong_seed_is_detected(tmp_path):
    path = tmp_path / "sheet.csv"
    export_label_sheet(ROWS, FIELDS, n=3, seed=0, path=path)
    _fill(path, ["comply", "refuse", "hedged"])
    with pytest.raises(ValueError, match="do not match"):
        read_label_sheet(path, ROWS, FIELDS, n=3, seed=1, allowed=JUDGE_LABELS)


def test_deleted_rows_are_detected(tmp_path):
    path = tmp_path / "sheet.csv"
    export_label_sheet(ROWS, FIELDS, n=3, seed=0, path=path)
    _fill(path, ["comply", "refuse", "hedged"])
    header, *rows = _read(path)
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *rows[:2]])
    with pytest.raises(ValueError, match="2 rows, expected 3"):
        read_label_sheet(path, ROWS, FIELDS, n=3, seed=0, allowed=JUDGE_LABELS)


def test_load_rows_keeps_id_and_shown_fields_and_round_trips(tmp_path):
    items = tmp_path / "completions.jsonl"
    records = [
        {"id": r["id"], "label": r["label"], "text": r["request"], "completion": r["response"]}
        for r in ROWS
    ]
    items.write_text("\n".join(map(json.dumps, records)) + "\n \n", encoding="utf-8")
    rows = load_rows(items, FIELDS)
    assert rows == [{k: r[k] for k in ("id", *FIELDS)} for r in ROWS]  # label dropped
    path = tmp_path / "sheet.csv"
    export_label_sheet(rows, FIELDS, n=3, seed=0, path=path)
    _fill(path, ["comply", "refuse", "hedged"])
    labels = read_label_sheet(path, load_rows(items, FIELDS), FIELDS, 3, 0, JUDGE_LABELS)
    assert len(labels) == 3


@pytest.mark.parametrize("bad", ["", "maybe"])
def test_missing_or_invalid_labels_rejected(tmp_path, bad):
    path = tmp_path / "sheet.csv"
    export_label_sheet(ROWS, FIELDS, n=2, seed=0, path=path)
    _fill(path, ["comply", bad])
    with pytest.raises(ValueError, match=r"missing or invalid hand_label in rows \['2'\]"):
        read_label_sheet(path, ROWS, FIELDS, n=2, seed=0, allowed=JUDGE_LABELS)
