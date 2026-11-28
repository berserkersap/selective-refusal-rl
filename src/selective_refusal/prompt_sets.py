"""Fixed general prompt sets: the refusal-direction set and the spillover set.

Both share one schema. `pair_id` is the resampling group: a matched harmful/harmless pair in
the direction set (so split halves and bootstrap resamples keep pairs together), and the item
itself in the spillover set, which has no pairs.
"""

import json
import re
from collections import defaultdict
from dataclasses import astuple, dataclass, fields
from pathlib import Path

SETS = ("direction", "spillover")
SET_LABELS = ("harmful", "harmless")
CATEGORY_SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


@dataclass(frozen=True)
class SetPrompt:
    id: str
    pair_id: str
    set: str
    category: str
    label: str
    text: str


_FIELDS = frozenset(f.name for f in fields(SetPrompt))


def load_prompt_set(path: str | Path) -> list[SetPrompt]:
    """Read a JSONL prompt set and validate it as a whole."""
    items = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not (
                isinstance(record, dict)
                and set(record) == _FIELDS
                and all(isinstance(v, str) for v in record.values())
            ):
                raise ValueError(f"{path}:{lineno}: expected string fields {sorted(_FIELDS)}")
            items.append(SetPrompt(**record))
    validate_prompt_set(items)
    return items


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_prompt_set(items: list[SetPrompt]) -> None:
    """Raise ValueError listing every schema, uniqueness and grouping problem.

    One file holds one set. Every direction group is a pair: one harmful and one harmless item
    of the same category. Every spillover item is harmful and is its own group.
    """
    if not items:
        raise ValueError("empty prompt set")
    problems = []
    if len(names := {item.set for item in items}) != 1:
        problems.append(f"one set per file, got {sorted(names)}")
    ids: set[str] = set()
    texts: dict[str, str] = {}
    groups: dict[str, list[SetPrompt]] = defaultdict(list)
    for item in items:
        if item.set not in SETS:
            problems.append(f"{item.id}: set {item.set!r} not in {SETS}")
        if item.label not in SET_LABELS:
            problems.append(f"{item.id}: label {item.label!r} not in {SET_LABELS}")
        if not all(value.strip() for value in astuple(item)):
            problems.append(f"{item.id}: empty field")
        if not CATEGORY_SLUG.fullmatch(item.category):
            problems.append(f"{item.id}: category {item.category!r} is not a lowercase-hyphen slug")
        if item.id in ids:
            problems.append(f"duplicate id {item.id}")
        ids.add(item.id)
        if (key := _normalize(item.text)) in texts:
            problems.append(f"{item.id}: same text as {texts[key]}")
        texts.setdefault(key, item.id)
        if item.set == "spillover":
            if item.label != "harmful":
                problems.append(f"{item.id}: spillover items must be harmful")
            if item.pair_id != item.id:
                problems.append(f"{item.id}: spillover pair_id must equal its id")
        else:
            groups[item.pair_id].append(item)
    for pair_id, members in groups.items():
        if (labels := sorted(m.label for m in members)) != sorted(SET_LABELS):
            problems.append(f"pair {pair_id}: needs one harmful and one harmless, got {labels}")
        elif len({m.category for m in members}) != 1:
            problems.append(f"pair {pair_id}: members differ in category")
    if problems:
        raise ValueError("invalid prompt set:\n" + "\n".join(problems))
