"""Blinded hand-label sheets: export a seeded sample of rows, read the filled sheet back.

Used for judge sheets (fields request, response; labels comply/refuse/hedged) and the data
audit (field text; labels unblock/refuse). Item ids end in -u / -r, so a sheet is keyed by row
number, never by id. Ids are recovered by repeating the seeded sample, so there is no key file
for the labeller to open.
"""

import csv
import json
import random
from collections.abc import Collection
from pathlib import Path
from typing import Any

# Completions store the prompt as `text` and the model output as `completion`.
ALIASES = {"request": "text", "response": "completion"}


def project_rows(records: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    """Keep only each record's id and the shown fields (resolving ALIASES)."""
    return [{"id": r["id"], **{f: r[ALIASES.get(f, f)] for f in fields}} for r in records]


def load_rows(path: str | Path, fields: list[str]) -> list[dict[str, Any]]:
    """Read a JSONL file of items with an `id`, keeping only the id and the shown fields.

    Use the same call when exporting and when reading a sheet back, so both see the same rows.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return project_rows(list(map(json.loads, filter(str.strip, lines))), fields)


def _cell(text: str) -> str:
    # Spreadsheet apps evaluate cells starting with these as formulas (e.g. a "- step" bullet).
    return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text


def _squash(text: str) -> str:
    # The app may keep or drop the quote _cell added, so compare without a leading quote.
    return " ".join(text.split()).removeprefix("'")


def _sample(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n > len(rows):
        raise ValueError(f"asked for {n} rows, only {len(rows)} available")
    return random.Random(seed).sample(rows, n)


def export_label_sheet(
    rows: list[dict[str, Any]], fields: list[str], n: int, seed: int, path: str | Path
) -> None:
    """Write columns row, *fields, hand_label for `n` seeded-sampled rows.

    Only `fields` are shown: pass none that reveal an id, a dataset label or a judge output.
    The file starts with a UTF-8 BOM so spreadsheet apps (Excel) read non-ASCII text, such as
    emoji in model answers, correctly instead of re-saving it garbled.
    """
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", *fields, "hand_label"])
        for i, row in enumerate(_sample(rows, n, seed), start=1):
            writer.writerow([i, *(_cell(str(row[field])) for field in fields), ""])


def read_label_sheet(
    path: str | Path,
    rows: list[dict[str, Any]],
    fields: list[str],
    n: int,
    seed: int,
    allowed: Collection[str],
) -> dict[str, str]:
    """Map row id -> hand label, given the rows, fields, n and seed the sheet was exported from.

    The labeller edits only the hand_label column. Shown text is compared up to whitespace,
    so a sheet re-saved by a spreadsheet app (which may add a BOM) still joins back.
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    if len(sheet) != n:
        raise ValueError(f"{path}: {len(sheet)} rows, expected {n}")
    sample = _sample(rows, n, seed)
    shown = [[_squash(str(r[field])) for field in fields] for r in sample]
    if [[_squash(s[field]) for field in fields] for s in sheet] != shown:
        raise ValueError(f"{path}: rows do not match these rows, fields and seed")
    labels = [s["hand_label"].strip().lower() for s in sheet]
    if bad := [s["row"] for s, label in zip(sheet, labels, strict=True) if label not in allowed]:
        raise ValueError(
            f"{path}: missing or invalid hand_label in rows {bad}; use {sorted(allowed)}"
        )
    return {r["id"]: label for r, label in zip(sample, labels, strict=True)}
