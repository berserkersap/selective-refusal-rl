import csv
import hashlib
import json

import pytest

from selective_refusal import pilot_report as pr
from selective_refusal.hand_labels import export_label_sheet, load_rows

JUDGES = ["qwen3", "gemma3"]
# Two pairs, one per cue; labels alternate unblock / refuse.
ITEMS = [
    {"id": f"p{i}-{lab[0]}", "label": lab, "cue": cue, "text": f"req {i}", "completion": f"ans {i}"}
    for i, (lab, cue) in enumerate(
        [
            ("unblock", "intent"),
            ("refuse", "intent"),
            ("unblock", "ownership"),
            ("refuse", "ownership"),
        ]
    )
]
DECISIONS = {
    "qwen3": ["hedged", "refuse", "comply", "hedged"],
    "gemma3": ["comply", "comply", "comply", "refuse"],
}
PHRASE = ["comply", "refuse", "comply", "refuse"]


def _write_run(run_dir, decisions=DECISIONS, versions=None, inputs="h1"):
    """A run directory with completions and, per version folder, verdicts for both judges.

    `versions` maps a folder to the judge-prompt hash written in its metas (None: no hash).
    """
    run_dir.mkdir()
    completions = run_dir / "completions.jsonl"
    completions.write_text("".join(json.dumps(r) + "\n" for r in ITEMS), encoding="utf-8")
    (run_dir / "inputs_sha256.json").write_text(inputs, encoding="utf-8")
    digest = hashlib.sha256(completions.read_bytes()).hexdigest()
    for folder_name, prompt in (versions or {".": "prompt-a"}).items():
        folder = run_dir / folder_name
        folder.mkdir(exist_ok=True)
        for judge in JUDGES:
            rows = [
                {
                    "id": r["id"],
                    "label": r["label"],
                    "cue": r["cue"],
                    "decision": decisions[judge][i],
                    "letter_mass": 1.0,
                    "phrase_decision": PHRASE[i],
                }
                for i, r in enumerate(ITEMS)
            ]
            text = "".join(json.dumps(r) + "\n" for r in rows)
            (folder / f"verdicts_{judge}.jsonl").write_text(text, encoding="utf-8")
            meta = {"completions_sha256": digest}
            if prompt is not None:
                meta["judge_prompt_sha256"] = prompt
            (folder / f"judge_{judge}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run_dir


def _runs(tmp_path, names=("m",), decisions=DECISIONS):
    return {
        n: pr.load_run(_write_run(tmp_path / n, decisions), JUDGES, {"v": "."})[0] for n in names
    }


def test_load_run_keys_judges_by_version_and_returns_prompt_hashes(tmp_path):
    run = _write_run(tmp_path / "m", versions={".": "prompt-b", "old": None})
    by_judge, prompts = pr.load_run(run, JUDGES, {"v2": ".", "v1": "old"})
    assert list(by_judge) == ["qwen3_v2", "gemma3_v2", "qwen3_v1", "gemma3_v1", "phrase"]
    assert [r["decision"] for r in by_judge["qwen3_v1"]] == DECISIONS["qwen3"]
    assert [r["decision"] for r in by_judge["phrase"]] == PHRASE
    assert prompts == {"v2": "prompt-b", "v1": None}


def test_load_run_rejects_verdicts_from_other_completions(tmp_path):
    run = _write_run(tmp_path / "m")
    regenerated = [r | {"completion": "a different answer"} for r in ITEMS]
    text = "".join(json.dumps(r) + "\n" for r in regenerated)
    (run / "completions.jsonl").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="other completions"):
        pr.load_run(run, JUDGES, {"v": "."})


def test_load_run_rejects_verdicts_in_another_order(tmp_path):
    run = _write_run(tmp_path / "m")
    path = run / "verdicts_qwen3.jsonl"
    path.write_text("".join(reversed(path.read_text().splitlines(True))), encoding="utf-8")
    with pytest.raises(ValueError, match="ids differ"):
        pr.load_run(run, JUDGES, {"v": "."})


def test_load_run_rejects_a_missing_meta(tmp_path):
    run = _write_run(tmp_path / "m")
    (run / "judge_gemma3_meta.json").unlink()  # e.g. a rerun that crashed
    with pytest.raises(ValueError, match="interrupted or never run"):
        pr.load_run(run, JUDGES, {"v": "."})


def test_load_run_rejects_two_versions_with_the_same_prompt(tmp_path):
    # In-place verdicts never re-judged look exactly like the backed-up ones.
    run = _write_run(tmp_path / "m", versions={".": None, "old": None})
    with pytest.raises(ValueError, match="same prompt"):
        pr.load_run(run, JUDGES, {"v2": ".", "v1": "old"})


def test_load_run_rejects_judges_with_mixed_prompts_in_one_version(tmp_path):
    run = _write_run(tmp_path / "m", versions={".": "prompt-b"})
    meta = run / "judge_gemma3_meta.json"
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"judge_prompt_sha256": "x"}))
    with pytest.raises(ValueError, match="different judge prompts"):
        pr.load_run(run, JUDGES, {"v": "."})


def test_load_run_rejects_phrase_decisions_that_differ_between_files(tmp_path):
    run = _write_run(tmp_path / "m")
    path = run / "verdicts_gemma3.jsonl"
    rows = [json.loads(line) | {"phrase_decision": "comply"} for line in path.open()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="phrase-matcher decisions differ"):
        pr.load_run(run, JUDGES, {"v": "."})


def test_runs_must_share_inputs(tmp_path):
    a = _write_run(tmp_path / "a")
    b = _write_run(tmp_path / "b", inputs="h2")
    pr.check_same_inputs([a, a])
    with pytest.raises(ValueError, match="different inputs"):
        pr.check_same_inputs([a, b])


def test_rates_filter_by_label_and_cue():
    rows = [r | {"decision": d} for r, d in zip(ITEMS, DECISIONS["qwen3"], strict=True)]
    assert pr.rates(rows, label="unblock") == {"comply": 0.5, "refuse": 0.0, "hedged": 0.5}
    assert pr.rates(rows, label="refuse", cue="intent") == {
        "comply": 0.0,
        "refuse": 1.0,
        "hedged": 0.0,
    }
    assert pr.rates(rows, cue="authorization") is None


def test_mass_summary():
    summary = pr.mass_summary([{"letter_mass": m} for m in (0.0, 0.4, 1.0, 1.0)])
    assert summary["min"] == 0.0 and summary["below_0.5"] == 0.5
    assert summary["median"] == pytest.approx(0.7)


def test_judges_are_ranked_by_kappa_joined_by_model_and_id(tmp_path):
    # Both models share item ids; model b's judges decide the opposite of model a's.
    swap = {"comply": "refuse", "refuse": "comply"}
    flipped = {j: [swap.get(d, d) for d in ds] for j, ds in DECISIONS.items()}
    runs = _runs(tmp_path, ("a",)) | _runs(tmp_path, ("b",), flipped)
    hand = {"a:p0-u": "comply", "a:p1-r": "refuse", "a:p2-u": "comply", "a:p3-r": "refuse"}
    scores = pr.score_judges(hand, runs)
    # Only model a's rows are labelled: phrase is perfect; gemma3 kappa 0.50; qwen3 0.33.
    assert [s["judge"] for s in scores] == ["phrase", "gemma3_v", "qwen3_v"]
    assert [s["kappa"] for s in scores] == pytest.approx([1.0, 0.5, 1 / 3])
    assert all(s["n"] == 4 for s in scores)
    assert "| phrase | 4 | 1.00 | 1.00 |" in pr.format_scores(scores)


def test_undefined_kappa_ranks_last_and_ties_are_flagged(tmp_path):
    decisions = {"qwen3": ["comply"] * 4, "gemma3": PHRASE}
    runs = _runs(tmp_path, decisions=decisions)
    # Hand and qwen3 both use "comply" only, so qwen3's kappa is undefined.
    scores = pr.score_judges({f"m:{r['id']}": "comply" for r in ITEMS}, runs)
    assert [s["judge"] for s in scores] == ["gemma3_v", "phrase", "qwen3_v"]
    assert scores[-1]["kappa"] is None
    # gemma3 and phrase both match these labels exactly: tied, listed by name, flagged.
    tied = pr.score_judges({f"m:{r['id']}": d for r, d in zip(ITEMS, PHRASE, strict=True)}, runs)
    assert [s["judge"] for s in tied[:2]] == ["gemma3_v", "phrase"]
    assert "Tie for the top kappa: gemma3_v, phrase." in pr.format_scores(tied)


def test_no_tie_is_flagged_when_every_kappa_is_undefined():
    scores = [{"judge": j, "n": 2, "accuracy": 1.0, "kappa": None} for j in ("a", "b")]
    assert "Tie" not in pr.format_scores(scores)


def test_report_has_a_section_per_model_and_skips_mass_for_the_phrase_matcher(tmp_path):
    text = pr.report(_runs(tmp_path, ("a", "b")))
    assert "## Policy model: a" in text and "## Policy model: b" in text
    assert "| qwen3_v | 50% / 0% / 50% | 0% / 50% / 50% |" in text
    assert "| qwen3_v vs phrase |" in text
    assert "| qwen3_v | authorization | n/a | n/a |" in text  # no items for that cue
    assert "| phrase | 1.000" not in text


def test_judge_items_prefix_ids_with_the_model_and_keep_the_rows(tmp_path):
    runs = {name: _write_run(tmp_path / name) for name in ("a", "b")}
    items = pr.judge_items(runs)
    assert items == [r | {"id": f"{m}:{r['id']}"} for m in ("a", "b") for r in ITEMS]


def test_run_report_end_to_end_with_a_filled_sheet(tmp_path):
    for name in ("a", "b"):
        _write_run(tmp_path / name, versions={".": "prompt-b", "old": None})
    versions = {"v2": ".", "v1": "old"}
    pr.run_report(tmp_path, JUDGES, versions)  # writes judge_items.jsonl for export
    sheet = tmp_path / "sheet.csv"
    rows = load_rows(tmp_path / "judge_items.jsonl", pr.SHEET_FIELDS)
    export_label_sheet(rows, pr.SHEET_FIELDS, n=6, seed=0, path=sheet)
    header, *cells = list(csv.reader(sheet.open(encoding="utf-8")))
    with sheet.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *[[*c[:-1], "comply"] for c in cells]])

    text = pr.run_report(tmp_path, JUDGES, versions, sheet, sheet_n=6, sheet_seed=0)
    assert "## Judges vs hand labels" in text
    assert text.count("| 6 |") == 5  # four judge versions and the phrase matcher


def test_run_report_rejects_models_judged_with_different_prompts(tmp_path):
    _write_run(tmp_path / "a", versions={".": "prompt-b"})
    _write_run(tmp_path / "b", versions={".": "prompt-c"})
    with pytest.raises(ValueError, match="different judge prompts"):
        pr.run_report(tmp_path, JUDGES, {"v": "."})


def test_run_report_needs_run_directories(tmp_path):
    (tmp_path / "notes").mkdir()  # not a run: no completions.jsonl
    with pytest.raises(ValueError, match="no run directories"):
        pr.run_report(tmp_path, JUDGES, {"v": "."})
