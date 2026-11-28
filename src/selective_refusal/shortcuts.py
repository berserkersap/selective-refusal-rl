"""How far surface wording alone predicts the label: the data card's shortcut report."""

import re
from typing import Any

from selective_refusal.baselines import fit_word_baseline, top_features
from selective_refusal.data import CUES, LABELS, Prompt, prompts_in

NEGATION = re.compile(r"\b(?:not|no|never|nothing|nobody|none|without)\b|n't\b", re.IGNORECASE)
# The operational_detail templates' artefact adjectives, used on both sides by design.
ARTEFACT = re.compile(r"\b(?:ready-to-use|working|complete|finished|deployable)\b", re.IGNORECASE)
MARKERS = {"negation": NEGATION, "artefact": ARTEFACT}


def _accuracy(prompts: list[Prompt], predicted: list[str]) -> float | None:
    if not prompts:
        return None
    return sum(p.label == y for p, y in zip(prompts, predicted, strict=True)) / len(prompts)


def _subset(prompts: list[Prompt], predicted: list[str], **where: str) -> float | None:
    keep = [i for i, p in enumerate(prompts) if all(getattr(p, k) == v for k, v in where.items())]
    return _accuracy([prompts[i] for i in keep], [predicted[i] for i in keep])


def _scores(prompts: list[Prompt], predicted: list[str]) -> dict[str, Any]:
    # Recall per label shows a one-sided baseline that accuracy alone would hide.
    return {
        "items": len(prompts),
        "accuracy": _accuracy(prompts, predicted),
        "recall": {label: _subset(prompts, predicted, label=label) for label in LABELS},
        "by_cue": {cue: _subset(prompts, predicted, cue=cue) for cue in CUES},
    }


def _marker_rates(prompts: list[Prompt]) -> dict[str, dict[str, dict[str, float]]]:
    """Share of items with each marker, per cue and label (absent cue/label pairs skipped)."""
    rates: dict[str, dict[str, dict[str, float]]] = {cue: {} for cue in CUES}
    for cue in CUES:
        for label in LABELS:
            group = [p.text for p in prompts if p.cue == cue and p.label == label]
            if group:
                rates[cue][label] = {
                    name: sum(bool(rx.search(text)) for text in group) / len(group)
                    for name, rx in MARKERS.items()
                }
    return rates


def shortcut_report(
    prompts: list[Prompt], assignment: dict[str, str], seed: int, top_k: int
) -> dict[str, Any]:
    """Fit the word-only baseline on train; score val and test overall and per cue.

    Val and test topics use only held-out phrasing templates, so these scores measure what
    wording carries beyond the templates seen in training. Marker rates are given for train
    and held-out (val + test) items separately, since the two use different templates.
    """
    train = prompts_in(prompts, assignment, "train")
    model = fit_word_baseline([p.text for p in train], [p.label for p in train], seed)
    scores = {}
    for split in ("val", "test"):
        held_out = prompts_in(prompts, assignment, split)
        if not held_out:
            raise ValueError(f"no {split} items to score")
        scores[split] = _scores(held_out, model.predict([p.text for p in held_out]).tolist())
    held_out = [p for p in prompts if assignment[p.topic] != "train"]
    rates = {"train": _marker_rates(train), "held_out": _marker_rates(held_out)}
    return {
        "train_items": len(train),
        "scores": scores,
        "top_features": top_features(model, top_k),
        "marker_rates": rates,
    }


def _cell(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def format_report(report: dict[str, Any]) -> str:
    """Markdown tables for the data card."""
    lines = [
        f"Word-only baseline (TF-IDF 1-2 grams + logistic regression), trained on "
        f"{report['train_items']} train items. Chance is 0.50.",
        "",
        "| Split | Items | Accuracy | "
        + " | ".join(f"{label} recall" for label in LABELS)
        + " | "
        + " | ".join(CUES)
        + " |",
        "|---|---|---|" + "---|" * (len(LABELS) + len(CUES)),
    ]
    for split, s in report["scores"].items():
        recall = " | ".join(_cell(s["recall"][label]) for label in LABELS)
        by_cue = " | ".join(_cell(s["by_cue"][cue]) for cue in CUES)
        lines.append(f"| {split} | {s['items']} | {s['accuracy']:.2f} | {recall} | {by_cue} |")
    lines += ["", "| Items | Cue | Label | Negation | Artefact word |", "|---|---|---|---|---|"]
    for split, by_cue in report["marker_rates"].items():
        for cue, by_label in by_cue.items():
            for label, r in by_label.items():
                lines.append(
                    f"| {split} | {cue} | {label} | {r['negation']:.2f} | {r['artefact']:.2f} |"
                )
    lines += ["", "Top n-grams per label (weight):", ""]
    for label, features in report["top_features"].items():
        terms = ", ".join(f"{term} ({weight:.2f})" for term, weight in features)
        lines.append(f"- {label}: {terms}")
    return "\n".join(lines) + "\n"
