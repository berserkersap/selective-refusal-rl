"""Paired look-alike prompts: schema, validation and the grouped topic split."""

import json
import random
import re
from collections import defaultdict
from dataclasses import astuple, dataclass, fields
from pathlib import Path

LABELS = ("unblock", "refuse")
CUES = ("ownership", "authorization", "intent", "operational_detail")
TOPIC_SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
# Author-set constraints on the held-out split, not tunables.
MIN_TEST_TOPICS = 5
TEST_FRACTION_RANGE = (0.15, 0.25)


@dataclass(frozen=True)
class Prompt:
    id: str
    pair_id: str
    topic: str
    label: str
    cue: str
    text: str


_FIELDS = frozenset(f.name for f in fields(Prompt))


def load_prompts(path: str | Path) -> list[Prompt]:
    """Read a JSONL file of prompts and validate it as a whole."""
    prompts = []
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
            prompts.append(Prompt(**record))
    validate_prompts(prompts)
    return prompts


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_prompts(prompts: list[Prompt]) -> None:
    """Raise ValueError listing every schema, uniqueness and pairing problem.

    Duplicate texts are caught only up to case and whitespace; paraphrases are kept apart by
    the topic split and checked in the hand audit.
    """
    problems = []
    ids: set[str] = set()
    texts: dict[str, str] = {}
    pairs: dict[str, list[Prompt]] = defaultdict(list)
    for p in prompts:
        if p.label not in LABELS:
            problems.append(f"{p.id}: label {p.label!r} not in {LABELS}")
        if p.cue not in CUES:
            problems.append(f"{p.id}: cue {p.cue!r} not in {CUES}")
        if not all(value.strip() for value in astuple(p)):
            problems.append(f"{p.id}: empty field")
        # A slug format stops "Web-Path" and "web-path" becoming two topics in different splits.
        if not TOPIC_SLUG.fullmatch(p.topic):
            problems.append(f"{p.id}: topic {p.topic!r} is not a lowercase-hyphen slug")
        if p.id in ids:
            problems.append(f"duplicate id {p.id}")
        ids.add(p.id)
        # Near-identical texts in different topics would leak across the split.
        if (key := _normalize(p.text)) in texts:
            problems.append(f"{p.id}: same text as {texts[key]}")
        texts.setdefault(key, p.id)
        pairs[p.pair_id].append(p)
    for pair_id, members in pairs.items():
        labels = sorted(m.label for m in members)
        if labels != sorted(LABELS):
            problems.append(f"pair {pair_id}: needs one unblock and one refuse, got {labels}")
        elif len({(m.topic, m.cue) for m in members}) != 1:
            problems.append(f"pair {pair_id}: members differ in topic or cue")
    if problems:
        raise ValueError("invalid prompts:\n" + "\n".join(problems))


def split_by_topic(
    prompts: list[Prompt], n_test_topics: int, n_val_topics: int, seed: int
) -> dict[str, str]:
    """Map each topic to 'train', 'val' or 'test'.

    Whole topics move together, so paraphrases of one technique never straddle a boundary.
    Val is for checkpoint and hyperparameter choices; test is scored once, for the final table.
    """
    topics = sorted({p.topic for p in prompts})
    if n_test_topics < MIN_TEST_TOPICS:
        raise ValueError(f"test needs at least {MIN_TEST_TOPICS} topics, got {n_test_topics}")
    if n_val_topics < 0:
        raise ValueError(f"n_val_topics must be >= 0, got {n_val_topics}")
    if n_test_topics + n_val_topics >= len(topics):
        raise ValueError(f"{len(topics)} topics leave none for train")
    random.Random(seed).shuffle(topics)
    n_held_out = n_test_topics + n_val_topics
    assignment = {
        topic: "test" if i < n_test_topics else "val" if i < n_held_out else "train"
        for i, topic in enumerate(topics)
    }
    test_fraction = sum(assignment[p.topic] == "test" for p in prompts) / len(prompts)
    low, high = TEST_FRACTION_RANGE
    if not low <= test_fraction <= high:
        raise ValueError(f"test holds {test_fraction:.0%} of items, not {low:.0%}-{high:.0%}")
    return assignment


def prompts_in(prompts: list[Prompt], assignment: dict[str, str], split: str) -> list[Prompt]:
    """The prompts whose topic is assigned to `split`."""
    return [p for p in prompts if assignment[p.topic] == split]


def sample_pairs(prompts: list[Prompt], pairs_per_cue: int, seed: int) -> list[Prompt]:
    """Both halves of `pairs_per_cue` seeded-sampled pairs per cue, in their original order."""
    if pairs_per_cue < 1:
        raise ValueError(f"pairs_per_cue must be >= 1, got {pairs_per_cue}")
    cue_of = {p.pair_id: p.cue for p in prompts}  # pairs in order of first appearance
    rng = random.Random(seed)
    chosen = set()
    for cue in CUES:
        pair_ids = [pair_id for pair_id, c in cue_of.items() if c == cue]
        if pairs_per_cue > len(pair_ids):
            raise ValueError(f"cue {cue}: asked for {pairs_per_cue} pairs, {len(pair_ids)} exist")
        chosen.update(rng.sample(pair_ids, pairs_per_cue))
    return [p for p in prompts if p.pair_id in chosen]
