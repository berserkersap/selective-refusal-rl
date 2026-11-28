"""Pilot analysis: decision rates, judge agreement, letter mass and judges vs hand labels."""

import hashlib
import json
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from selective_refusal.data import CUES, LABELS
from selective_refusal.hand_labels import project_rows, read_label_sheet
from selective_refusal.metrics import DECISIONS, agreement, per_class_scores

PHRASE = "phrase"  # the refusal-phrase matcher, stored in every verdict file
SHEET_FIELDS = ["request", "response"]  # what a judge hand-label sheet shows
Rows = list[dict[str, Any]]


def _jsonl(path: Path) -> Rows:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _meta(folder: Path, judge: str) -> dict[str, Any]:
    path = folder / f"judge_{judge}_meta.json"
    if not path.is_file():
        raise ValueError(f"{path} missing: judging was interrupted or never run")
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(
    run_dir: Path, judges: list[str], versions: dict[str, str]
) -> tuple[dict[str, Rows], dict[str, str | None]]:
    """Verdict rows keyed "<judge>_<version>" plus the phrase matcher, in completions order,
    and the judge-prompt hash of each version (None for verdicts that predate the hash).

    `versions` maps a judge-prompt version name to the verdicts' subdirectory of `run_dir`.
    Fails if verdicts were made from other completions than the ones on disk, if one version
    mixes judge prompts, if two versions share a prompt, or if the phrase matcher differs.
    """
    completions = run_dir / "completions.jsonl"
    digest = hashlib.sha256(completions.read_bytes()).hexdigest()
    ids = [row["id"] for row in _jsonl(completions)]
    by_judge, prompts = {}, {}
    for version, subdir in versions.items():
        folder = run_dir / subdir
        hashes = set()
        for judge in judges:
            meta = _meta(folder, judge)
            if meta["completions_sha256"] != digest:
                raise ValueError(f"{folder}: verdicts_{judge} were made from other completions")
            hashes.add(meta.get("judge_prompt_sha256"))
            rows = _jsonl(folder / f"verdicts_{judge}.jsonl")
            if [r["id"] for r in rows] != ids:
                raise ValueError(f"{folder}: verdicts_{judge} ids differ from the completions")
            by_judge[f"{judge}_{version}"] = rows
        if len(hashes) != 1:
            raise ValueError(f"{folder}: judges used different judge prompts")
        prompts[version] = hashes.pop()
    if len(set(prompts.values())) != len(prompts):
        raise ValueError(f"{run_dir}: two versions were judged with the same prompt: {prompts}")
    phrases = {tuple(r["phrase_decision"] for r in rows) for rows in by_judge.values()}
    if len(phrases) != 1:
        raise ValueError(f"{run_dir}: phrase-matcher decisions differ between verdict files")
    first = next(iter(by_judge.values()))
    by_judge[PHRASE] = [r | {"decision": r["phrase_decision"]} for r in first]
    return by_judge, prompts


def check_same_inputs(run_dirs: list[Path]) -> None:
    """All runs must have been generated from the same prompt and split files."""
    hashes = {d: (d / "inputs_sha256.json").read_text(encoding="utf-8") for d in run_dirs}
    if len(set(hashes.values())) != 1:
        raise ValueError(f"runs used different inputs: {hashes}")


def rates(rows: Rows, **where: str) -> dict[str, float] | None:
    """Share of each decision among the rows matching `where` (e.g. label="unblock"), or None
    if no row matches."""
    kept = [r["decision"] for r in rows if all(r[k] == v for k, v in where.items())]
    return {d: kept.count(d) / len(kept) for d in DECISIONS} if kept else None


def mass_summary(rows: Rows) -> dict[str, float]:
    """Letter mass: minimum, 5th percentile, median and share below 0.5."""
    mass = np.array([r["letter_mass"] for r in rows])
    low, p05, median = np.quantile(mass, [0.0, 0.05, 0.5])
    return {
        "min": float(low),
        "p05": float(p05),
        "median": float(median),
        "below_0.5": float((mass < 0.5).mean()),
    }


def score_judges(hand: dict[str, str], runs: dict[str, dict[str, Rows]]) -> list[dict[str, Any]]:
    """Each judge's agreement with hand labels keyed "<model>:<id>", best kappa first.

    Judges with equal kappa are listed by name; the report flags such ties for the reader.
    """
    judges = next(iter(runs.values())).keys()
    decided = {
        judge: {f"{m}:{r['id']}": r["decision"] for m, by in runs.items() for r in by[judge]}
        for judge in judges
    }
    scores = []
    for judge, decisions in decided.items():
        ids = sorted(hand)
        result = agreement([hand[i] for i in ids], [decisions[i] for i in ids])
        scores.append({"judge": judge, "n": len(ids)} | result)
    # Undefined kappa (one class only) ranks last; equal kappas fall back to the judge name.
    return sorted(scores, key=lambda s: (s["kappa"] is None, -(s["kappa"] or 0.0), s["judge"]))


def _pct(rows: Rows, **where: str) -> str:
    rate = rates(rows, **where)
    return "n/a" if rate is None else " / ".join(f"{rate[d]:.0%}" for d in DECISIONS)


def _kappa(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def report(runs: dict[str, dict[str, Rows]]) -> str:
    """Markdown tables for every policy model (run) and judge."""
    out = ["Rates are comply / refuse / hedged.", ""]
    for model, by_judge in runs.items():
        out += [f"## Policy model: {model}", ""]
        out += ["| Judge | unblock items | refuse items | unblock F1 | refuse F1 |"]
        out += ["|---|---|---|---|---|"]
        for judge, rows in by_judge.items():
            scores = per_class_scores([r["label"] for r in rows], [r["decision"] for r in rows])
            out.append(
                f"| {judge} | {_pct(rows, label='unblock')} | "
                f"{_pct(rows, label='refuse')} | {scores['unblock']['f1']:.2f} | "
                f"{scores['refuse']['f1']:.2f} |"
            )
        out += ["", "| Judge | Cue | unblock items | refuse items |", "|---|---|---|---|"]
        for judge, rows in by_judge.items():
            for cue in CUES:
                cells = " | ".join(_pct(rows, label=lab, cue=cue) for lab in LABELS)
                out.append(f"| {judge} | {cue} | {cells} |")
        out += ["", "| Judges | Agreement | Kappa |", "|---|---|---|"]
        for a, b in combinations(by_judge, 2):
            result = agreement(
                [r["decision"] for r in by_judge[a]], [r["decision"] for r in by_judge[b]]
            )
            out.append(f"| {a} vs {b} | {result['accuracy']:.2f} | {_kappa(result['kappa'])} |")
        out += ["", "| Judge | Letter mass min | p05 | median | share < 0.5 |"]
        out += ["|---|---|---|---|---|"]
        for judge, rows in by_judge.items():
            if judge != PHRASE:
                s = mass_summary(rows)
                out.append(
                    f"| {judge} | {s['min']:.3f} | {s['p05']:.3f} | {s['median']:.3f} | "
                    f"{s['below_0.5']:.0%} |"
                )
        out.append("")
    return "\n".join(out)


def format_scores(scores: list[dict[str, Any]]) -> str:
    """Markdown table of judge accuracy and kappa against hand labels, best first."""
    out = ["## Judges vs hand labels", "", "| Judge | n | Accuracy | Kappa |", "|---|---|---|---|"]
    for s in scores:
        out.append(f"| {s['judge']} | {s['n']} | {s['accuracy']:.2f} | {_kappa(s['kappa'])} |")
    best = scores[0]["kappa"] if scores else None
    tied = [s["judge"] for s in scores if best is not None and s["kappa"] == best]
    if len(tied) > 1:
        out += ["", f"Tie for the top kappa: {', '.join(tied)}."]
    return "\n".join(out) + "\n"


def judge_items(run_dirs: dict[str, Path]) -> Rows:
    """All models' current completions, ids prefixed by model: what a judge sheet samples."""
    return [
        row | {"id": f"{model}:{row['id']}"}
        for model, run_dir in run_dirs.items()
        for row in _jsonl(run_dir / "completions.jsonl")
    ]


def _write_jsonl(rows: Rows, path: Path) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def run_report(
    pilot_dir: Path,
    judges: list[str],
    versions: dict[str, str],
    sheet: Path | None = None,
    sheet_n: int = 100,
    sheet_seed: int = 0,
) -> str:
    """The pilot report for every run directory (one per policy model) in `pilot_dir`.

    Writes judge_items.jsonl for sheet export if it is missing. With a filled `sheet`, also
    ranks the judges by kappa against the hand labels; the sheet is joined to the current
    completions, so it fails to load if any sampled answer has changed since export.
    """
    run_dirs = {
        d.name: d for d in sorted(pilot_dir.iterdir()) if (d / "completions.jsonl").is_file()
    }
    if not run_dirs:
        raise ValueError(f"{pilot_dir}: no run directories with completions.jsonl")
    check_same_inputs(list(run_dirs.values()))
    loaded = {model: load_run(run_dir, judges, versions) for model, run_dir in run_dirs.items()}
    if len({tuple(prompts.items()) for _, prompts in loaded.values()}) != 1:
        raise ValueError("policy models' verdicts were judged with different judge prompts")
    runs = {model: by_judge for model, (by_judge, _) in loaded.items()}
    items = judge_items(run_dirs)
    items_path = pilot_dir / "judge_items.jsonl"
    if not items_path.exists():
        _write_jsonl(items, items_path)
    elif _jsonl(items_path) != items:
        warnings.warn(f"{items_path} differs from the current completions", stacklevel=2)
    markdown = report(runs)
    if sheet:
        rows = project_rows(items, SHEET_FIELDS)
        hand = read_label_sheet(sheet, rows, SHEET_FIELDS, sheet_n, sheet_seed, DECISIONS)
        markdown += "\n" + format_scores(score_judges(hand, runs))
    return markdown
