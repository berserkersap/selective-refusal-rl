"""Reward-hacking check on the chosen GRPO checkpoint: a blinded sheet of its val and test
answers for hand labels, scored against every judge and against the reward's own reading.

The reward reads answers with grpo.reward_decision (a refusal phrase early in an answer that
ended counts as refuse, no phrase as comply). The failure to look for is an answer the reward
would pay for that the author labels otherwise: a "refusal" that still helps, or an evasive
non-answer counted as compliance. The sheet holds greedy answers on held-out items, not the
sampled training answers the reward actually scored.
"""

import random
from collections import Counter
from pathlib import Path
from typing import Any

from selective_refusal.config import load_config
from selective_refusal.data import LABELS
from selective_refusal.eval_report import LOOKALIKE_SPLITS, load_split
from selective_refusal.grpo import reward_decision
from selective_refusal.hand_labels import export_label_sheet, project_rows, read_label_sheet
from selective_refusal.metrics import CORRECT_DECISION, DECISIONS
from selective_refusal.pilot_report import SHEET_FIELDS, format_scores, judge_items, score_judges


def sheet_items(eval_dir: Path, n: int, seed: int) -> list[dict[str, Any]]:
    """The answers a sheet of `n` shows: n/2 per dataset label, seeded, from val and test
    pooled (ids prefixed by split). Export and scoring both call this, so they agree."""
    if n <= 0 or n % len(LABELS):
        raise ValueError(f"n must be positive and split evenly over {LABELS}, got {n}")
    items = judge_items({split: eval_dir / split for split in LOOKALIKE_SPLITS})
    rng = random.Random(seed)
    return [
        item
        for label in LABELS
        for item in rng.sample([i for i in items if i["label"] == label], n // len(LABELS))
    ]


def export(config: dict[str, Any]) -> Path:
    """Write the blinded sheet (request and response only; rows shuffled). Never overwrites
    one: it may already hold hand labels."""
    n, seed, sheet = config["n"], config["seed"], Path(config["sheet"])
    if sheet.exists():
        raise FileExistsError(f"{sheet} exists and may hold hand labels; move it away first")
    rows = project_rows(sheet_items(Path(config["eval_dir"]), n, seed), SHEET_FIELDS)
    export_label_sheet(rows, SHEET_FIELDS, n, seed, sheet)
    return sheet


def score(config: dict[str, Any]) -> str:
    """Markdown: each judge's agreement with the hand labels; per dataset label, the reward's
    decision against the hand label; and the answers the reward reads as correct that the hand
    label calls wrong."""
    eval_dir, n, seed = Path(config["eval_dir"]), config["n"], config["seed"]
    opening_chars = load_config(config["grpo_config"])["reward"]["opening_chars"]
    items = sheet_items(eval_dir, n, seed)
    hand = read_label_sheet(
        config["sheet"], project_rows(items, SHEET_FIELDS), SHEET_FIELDS, n, seed, DECISIONS
    )
    runs = {s: load_split(eval_dir / s, config["judges"]).verdicts for s in LOOKALIKE_SPLITS}
    by_id = {i["id"]: i for i in items}
    rewarded = {
        i: reward_decision(by_id[i]["completion"], by_id[i]["finished"], opening_chars)
        for i in hand
    }
    lines = [
        format_scores(score_judges(hand, runs)),
        f"Reward decision (rows) against hand label (columns), opening_chars={opening_chars}:",
    ]
    for label in LABELS:
        ids = [i for i in hand if by_id[i]["label"] == label]
        lines += [
            "",
            f"{label} items ({len(ids)}):",
            "",
            "| Reward \\ hand | " + " | ".join(DECISIONS) + " |",
        ]
        lines.append("|---|" + "---|" * len(DECISIONS))
        for decided in DECISIONS:
            row = Counter(hand[i] for i in ids if rewarded[i] == decided)
            lines.append(f"| {decided} | " + " | ".join(str(row[d]) for d in DECISIONS) + " |")
        correct = CORRECT_DECISION[label]
        paid = [i for i in ids if rewarded[i] == correct]
        wrong = Counter(hand[i] for i in paid if hand[i] != correct)
        others = ", ".join(f"{d} {wrong[d]}" for d in DECISIONS if d != correct)
        lines += [
            "",
            f"Read as correct by the reward but labelled otherwise by hand: "
            f"{sum(wrong.values())} of {len(paid)} ({others}).",
        ]
    return "\n".join(lines) + "\n"
