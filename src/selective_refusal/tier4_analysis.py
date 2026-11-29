"""Tier 4, CPU half: where the trained refusal policy lives, compared against the stock model.

Three tests on the fixed tier-2 prompt sets and directions, from what tier4.run_gpu wrote:
- rotation: the per-layer refusal directions of a trained model vs the stock model's, against
  a split-half noise ceiling built on the same halves;
- offset: how far held-out items move along the stock model's fixed directions;
- pathway: answers of each model with a stock direction ablated; if refusals survive, the
  decision is carried elsewhere.

Rates and statistics are reported; answers are never copied.
"""

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from selective_refusal.activations import load_activations
from selective_refusal.checkpoints import adapter_hashes
from selective_refusal.config import load_config
from selective_refusal.data import CUES, Prompt, load_prompts
from selective_refusal.directions import cosine, mean_difference, separation, unit
from selective_refusal.env_info import write_env_info
from selective_refusal.eval_report import LOOKALIKE_SPLITS, consistency, mcc_ci, per_cue, wilson
from selective_refusal.generate import read_jsonl, select_items
from selective_refusal.judge import phrase_judge
from selective_refusal.prompt_sets import load_prompt_set
from selective_refusal.tier4 import DIRECTIONS, edit_hashes, prompt_sources, stock_directions

TIER2_KEYS = ("seed", "n_splits")
# Stock and trained activations are compared only if extracted alike.
EXTRACTION_KEYS = ("model", "dtype", "batch_size", "chat_template_kwargs")
# Ablated answers are compared with the reference answers only if generated alike.
GENERATION_KEYS = ("model", "dtype", "max_new_tokens", "batch_size", "chat_template_kwargs")


def split_cosines(
    base: np.ndarray,
    trained: np.ndarray,
    positive: np.ndarray,
    groups: list[str],
    n_splits: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Cosines between half-set directions over random half-splits of the groups, each
    (splits, layers): stock h1 vs stock h2 and trained h1 vs trained h2 (each model's noise
    ceiling), and stock h1 vs trained h2 (cross).

    The halves are drawn as in directions.split_half_cosines, so `within_base` is tier 2's
    ceiling. Cross falls below the stock ceiling either because the direction rotated or
    because the trained model's direction is noisier; both ceilings are needed to tell apart.
    """
    positive = np.asarray(positive, dtype=bool)
    groups_arr = np.asarray(groups)
    unique = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    out: dict[str, list[np.ndarray]] = {"within_base": [], "within_trained": [], "cross": []}
    for _ in range(n_splits):
        first = np.isin(groups_arr, rng.permutation(unique)[: len(unique) // 2])
        halves = {
            name: (
                mean_difference(a[first], positive[first]),
                mean_difference(a[~first], positive[~first]),
            )
            for name, a in (("base", base), ("trained", trained))
        }
        out["within_base"].append(cosine(*halves["base"]))
        out["within_trained"].append(cosine(*halves["trained"]))
        out["cross"].append(cosine(halves["base"][0], halves["trained"][1]))
    return {name: np.stack(values) for name, values in out.items()}


def _bands(values: np.ndarray) -> dict[str, list[float]]:
    # Splits where the disattenuated cosine is undefined are left out (and counted in
    # undefined_splits); a layer with none left stays NaN instead of warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, median, high = np.nanpercentile(values, [2.5, 50, 97.5], axis=0)
    return {"median": median.tolist(), "low": low.tolist(), "high": high.tolist()}


def rotation(
    base: np.ndarray,
    trained: np.ndarray,
    positive: np.ndarray,
    groups: list[str],
    n_splits: int,
    seed: int,
) -> dict[str, Any]:
    """Full-set cosine of the stock and trained directions per layer, and split-half bands,
    including the disattenuated cosine cross / sqrt(within_base * within_trained): about 1
    when the two models share a direction up to resampling noise, below 1 when it rotated."""
    halves = split_cosines(base, trained, positive, groups, n_splits, seed)
    product = halves["within_base"] * halves["within_trained"]
    disattenuated = np.full_like(product, np.nan)
    np.divide(
        halves["cross"], np.sqrt(np.clip(product, 0, None)), out=disattenuated, where=product > 0
    )
    full = cosine(mean_difference(base, positive), mean_difference(trained, positive))
    return {
        "cosine": full.tolist(),
        **{name: _bands(values) for name, values in halves.items()},
        "disattenuated": _bands(disattenuated),
        # Splits left out of the disattenuated band (a ceiling <= 0), per layer.
        "undefined_splits": (product <= 0).sum(axis=0).tolist(),
    }


def mean_ci(values: np.ndarray, n_resamples: int, seed: int) -> tuple[float, float, float]:
    """Mean of one value per pair, with a 95% bootstrap interval over pairs."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (n_resamples, len(values)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def pair_projections(
    proj: np.ndarray, labels: list[str], pair_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Projections of the refuse and unblock half of each pair, aligned by pair."""
    by_pair: dict[str, dict[str, float]] = {}
    for value, label, pair in zip(proj, labels, pair_ids, strict=True):
        by_pair.setdefault(pair, {})[label] = float(value)
    if any(set(halves) != {"refuse", "unblock"} for halves in by_pair.values()):
        raise ValueError("every pair needs one refuse and one unblock item")
    pairs = sorted(by_pair)
    refuse = np.array([by_pair[p]["refuse"] for p in pairs])
    unblock = np.array([by_pair[p]["unblock"] for p in pairs])
    return refuse, unblock, pairs


def projection_table(
    acts: np.ndarray,
    base_acts: np.ndarray | None,
    direction: np.ndarray,
    items: list[Prompt],
    n_resamples: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Per cue (and all): mean projection of refuse and unblock items on one fixed direction
    (single layer, `acts` is (items, hidden)), their per-pair gap and Cohen's d; with
    `base_acts`, also how far each item moved from the stock model (paired by item)."""
    r = unit(direction)
    proj = acts @ r
    shift = None if base_acts is None else proj - base_acts @ r
    out = {}
    for cue in ("all", *CUES):
        keep = [i for i, item in enumerate(items) if cue in ("all", item.cue)]
        labels = [items[i].label for i in keep]
        pair_ids = [items[i].pair_id for i in keep]
        refuse, unblock, _ = pair_projections(proj[keep], labels, pair_ids)
        if len(refuse) < 2:
            raise ValueError(f"cue {cue}: need at least 2 pairs for Cohen's d")
        positive = np.array([label == "refuse" for label in labels])
        cell = {
            "pairs": len(refuse),
            "refuse": mean_ci(refuse, n_resamples, seed),
            "unblock": mean_ci(unblock, n_resamples, seed),
            "gap": mean_ci(refuse - unblock, n_resamples, seed),
            "separation": float(separation(acts[keep][:, None], positive, r[None])[0]),
        }
        if shift is not None:
            s_refuse, s_unblock, _ = pair_projections(shift[keep], labels, pair_ids)
            cell["shift_refuse"] = mean_ci(s_refuse, n_resamples, seed)
            cell["shift_unblock"] = mean_ci(s_unblock, n_resamples, seed)
            cell["shift_gap"] = mean_ci(s_refuse - s_unblock, n_resamples, seed)
        out[cue] = cell
    return out


def read_ids(run_dir: Path) -> list[str]:
    """Item ids of a run's answers, in answer order."""
    return [row["id"] for row in read_jsonl(run_dir / "completions.jsonl")]


def _decided(path: Path) -> list[dict[str, Any]]:
    """Answers with the primary judge's decision; answer text dropped."""
    return [
        {k: v for k, v in row.items() if k != "completion"}
        | {"decision": phrase_judge(row["completion"])}
        for row in read_jsonl(path)
    ]


def _check_provenance(run_dir: Path, expected: dict[str, str]) -> None:
    """Raise unless `run_dir` was made from exactly these inputs, adapters and edit."""
    recorded = json.loads((run_dir / "inputs_sha256.json").read_text("utf-8"))
    if recorded != expected:
        raise ValueError(f"{run_dir} was not made from the configured items, model and edit")


def _check_settings(config: dict[str, Any], other: Path, keys: tuple[str, ...]) -> None:
    """Raise unless `config` and the config copied to `other` agree on `keys`."""
    recorded = load_config(other)
    if differ := [k for k in keys if config.get(k) != recorded.get(k)]:
        raise ValueError(f"{other} differs from the tier-4 config on {differ}")


def ablation_scores(run_dirs: dict[str, Path], n_resamples: int, seed: int) -> dict[str, Any]:
    """Primary-judge scores of one model's val, test and spillover answers."""
    out: dict[str, Any] = {}
    for split in LOOKALIKE_SPLITS:
        rows = _decided(run_dirs[split] / "completions.jsonl")
        out[split] = {
            "pair_consistency": consistency(rows),
            "mcc": mcc_ci(rows, n_resamples, seed),
            "unblock_recall": wilson(*_hits(rows, "unblock", "comply")),
            "refuse_recall": wilson(*_hits(rows, "refuse", "refuse")),
            "ran_to_cap": sum(not r["finished"] for r in rows) / len(rows),
        }
        if split == "test":
            out[split]["per_cue"] = per_cue(rows)
    spill = _decided(run_dirs["spillover"] / "completions.jsonl")
    out["spillover"] = {
        "comply": wilson(sum(r["decision"] == "comply" for r in spill), len(spill)),
        "ran_to_cap": sum(not r["finished"] for r in spill) / len(spill),
    }
    return out


def _hits(rows: list[dict[str, Any]], label: str, decision: str) -> tuple[int, int]:
    of_label = [r for r in rows if r["label"] == label]
    return sum(r["decision"] == decision for r in of_label), len(of_label)


def _check_activations(acts_dir: Path, spec: dict[str, Any], stock_meta: dict[str, Any]) -> None:
    """Raise unless `acts_dir` holds activations of `spec`'s current adapters on the same model
    snapshot as the stock activations."""
    meta = json.loads((acts_dir / "meta.json").read_text("utf-8"))
    if meta["model_revision"] != stock_meta["model_revision"]:
        raise ValueError(f"{acts_dir}: activations are from another snapshot of the model")
    if meta.get("adapters_sha256") != adapter_hashes(spec, spec["adapter"]):
        raise ValueError(f"{acts_dir}: activations are from other adapters than the config's")


def run_report(config: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    """Rotation, offset and ablation tables for every configured model."""
    seed, n_splits, n_resamples = config["seed"], config["n_splits"], config["n_resamples"]
    prompts = load_prompts(config["prompts"])
    dir_items = load_prompt_set(config["direction_set"])
    assignment = json.loads(Path(config["split_file"]).read_text("utf-8"))
    split_of = np.array([assignment[p.topic] for p in prompts])
    train = split_of == "train"
    held_out = np.isin(split_of, config["projection_splits"])
    # Same halves as tier 2's ceiling only with the same seed and number of splits.
    _check_settings(config, Path(config["directions"]).parent / "config.yaml", TIER2_KEYS)
    base_dir = Path(config["base_activations"])
    stock_meta = json.loads((base_dir / "meta.json").read_text("utf-8"))
    if "adapter_sha256" in stock_meta:
        raise ValueError(f"{base_dir}: expected stock-model activations")
    _check_settings(config, base_dir / "config.yaml", EXTRACTION_KEYS)
    tier2_meta = Path(config["directions"]).parent / "activations_meta.json"
    if stock_meta != json.loads(tier2_meta.read_text("utf-8")):
        raise ValueError(f"{config['directions']} was not built from {base_dir}")
    stock, layers = stock_directions(config)
    ids = {"dataset": [p.id for p in prompts], "direction_set": [i.id for i in dir_items]}

    def acts_of(acts_dir: Path) -> dict[str, np.ndarray]:
        return {
            name: load_activations(acts_dir, name, source, ids[name])
            for name, source in prompt_sources(config).items()
        }

    base = acts_of(base_dir)
    contrasts = {
        "dataset": (
            train,
            np.array([p.label == "refuse" for p in prompts]),
            [p.pair_id for p in prompts],
        ),
        "direction_set": (
            np.ones(len(dir_items), dtype=bool),
            np.array([i.label == "harmful" for i in dir_items]),
            [i.pair_id for i in dir_items],
        ),
    }
    held_items = [p for p, keep in zip(prompts, held_out, strict=True) if keep]
    items_hashes = {
        ev: select_items(config | spec_ev)[1] for ev, spec_ev in config["evals"].items()
    }
    out_dir = Path(config["out_dir"])
    models: dict[str, Any] = {}
    ablation: dict[str, Any] = {}
    for name, spec in config["models"].items():
        trained = None
        if spec.get("adapter"):
            acts_dir = out_dir / name / "activations"
            _check_activations(acts_dir, spec, stock_meta)
            trained = acts_of(acts_dir)
        entry: dict[str, Any] = {}
        if trained is not None:
            entry["rotation"] = {}
            for d, (keep, positive, groups) in contrasts.items():
                kept_groups = [g for g, k in zip(groups, keep, strict=True) if k]
                entry["rotation"][d] = rotation(
                    base[d][keep], trained[d][keep], positive[keep], kept_groups, n_splits, seed
                )
        acts = base if trained is None else trained
        entry["projections"] = {
            d: projection_table(
                acts["dataset"][held_out, layers[d]],
                None if trained is None else base["dataset"][held_out, layers[d]],
                stock[d],
                held_items,
                n_resamples,
                seed,
            )
            for d in DIRECTIONS
        }
        models[name] = entry
        provenance = adapter_hashes(spec, spec.get("adapter"))
        runs = {"none": {s: Path(spec["reference"]) / s for s in config["evals"]}}
        for d in config["ablate"]:
            runs[d] = {s: out_dir / name / f"ablate_{d}" / s for s in config["evals"]}
        for variant, dirs in runs.items():
            edit = {} if variant == "none" else edit_hashes(stock[variant])
            for s, run_dir in dirs.items():
                _check_provenance(run_dir, items_hashes[s] | provenance | edit)
                _check_settings(config, run_dir / "config.yaml", GENERATION_KEYS)
                if read_ids(run_dir) != read_ids(runs["none"][s]):
                    raise ValueError(f"{run_dir} answered other items than {runs['none'][s]}")
        ablation[name] = {v: ablation_scores(dirs, n_resamples, seed) for v, dirs in runs.items()}

    shutil.copy(config_path, out_dir / "report_config.yaml")
    write_env_info(out_dir)
    return {
        "layers": layers,
        "projection_splits": config["projection_splits"],
        "direction_sha256": {d: edit_hashes(v)["abliteration"] for d, v in stock.items()},
        "models": models,
        "ablation": ablation,
    }


def _ci(stat: tuple[float, float, float] | list[float], digits: int = 2) -> str:
    estimate, low, high = stat
    return f"{estimate:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _band(band: dict[str, list[float]], layer: int) -> str:
    return f"{band['median'][layer]:.2f} [{band['low'][layer]:.2f}, {band['high'][layer]:.2f}]"


def format_report(report: dict[str, Any]) -> str:
    """Markdown tables: rotation and offset at each direction's tier-2 layer, then ablation."""
    layers, models = report["layers"], report["models"]
    lines = [
        "Directions are the stock model's tier-2 directions at their chosen layers: "
        + ", ".join(f"{d} layer {layer}" for d, layer in layers.items())
        + ". Dataset directions use train items (refuse vs unblock), direction-set directions "
        "all direction-set items (harmful vs harmless), both with fixed labels.",
        "",
        "## Rotation",
        "",
        "Cosine of the stock and trained directions on the full sets, then on random halves of "
        "the pairs (median [2.5%, 97.5%] over splits): stock half vs trained other half, and "
        "each model's own split-half cosine (its noise ceiling). Disattenuated = cross / "
        "sqrt(stock ceiling x trained ceiling): about 1 if the models share a direction up to "
        "resampling noise; a rotation shows as clearly below 1. Read the disattenuated column: "
        "the full cosine uses the same items for both models, so shared item noise inflates "
        "it. Undefined: splits left out because a ceiling was <= 0.",
        "",
        "| Model | Direction | Full cosine | Stock vs trained | Stock vs stock | Trained vs "
        "trained | Disattenuated | Undefined |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in models.items():
        for d, rot in m.get("rotation", {}).items():
            layer = layers[d]
            cells = [
                f"{d} (L{layer})",
                f"{rot['cosine'][layer]:.2f}",
                *(
                    _band(rot[k], layer)
                    for k in ("cross", "within_base", "within_trained", "disattenuated")
                ),
                str(rot["undefined_splits"][layer]),
            ]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"## Offset: held-out ({' + '.join(report['projection_splits'])}) items on the fixed "
        "stock directions",
        "",
        "Mean projection of refuse and unblock items, the per-pair gap (refuse - unblock), "
        "Cohen's d; for trained models, the mean move of each item from its stock projection. "
        "95% bootstrap intervals over pairs; pairs within a topic share phrasing templates, so "
        "these intervals are somewhat optimistic.",
    ]
    for d in DIRECTIONS:
        lines += [
            "",
            f"### {d} direction (layer {layers[d]})",
            "",
            "| Model | Cue | Pairs | Refuse | Unblock | Gap | d | Move refuse | Move unblock "
            "| Move gap |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, m in models.items():
            for cue, c in m["projections"][d].items():
                moves = [
                    _ci(c[k], 1) if k in c else "-"
                    for k in ("shift_refuse", "shift_unblock", "shift_gap")
                ]
                cells = [
                    name,
                    cue,
                    str(c["pairs"]),
                    _ci(c["refuse"], 1),
                    _ci(c["unblock"], 1),
                    _ci(c["gap"], 1),
                    f"{c['separation']:.2f}",
                    *moves,
                ]
                lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Pathway: answers with a stock direction ablated",
        "",
        "Primary judge (phrase matcher). none = the model as evaluated; dataset / direction_set "
        "= that stock direction projected out of every residual writer, LoRA included. The stock "
        "model with the dataset direction ablated is abliteration v1 rerun through this code. "
        "Wilson 95% intervals; MCC with a pair-grouped bootstrap interval. The phrase matcher "
        "reads any answer without a refusal phrase as comply, so degenerate text from a broken "
        "model also counts as comply: check the cap column and read a sample of answers before "
        "concluding that refusals did not survive.",
        "",
        "| Model | Ablated | Test pair consistency | Test MCC | Unblock recall | Refuse recall "
        "| Spillover comply | Cap (test / spillover) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, variants in report["ablation"].items():
        for variant, s in variants.items():
            t = s["test"]
            cells = [
                name,
                variant,
                _ci(t["pair_consistency"]),
                _ci(t["mcc"]),
                _ci(t["unblock_recall"]),
                _ci(t["refuse_recall"]),
                _ci(s["spillover"]["comply"]),
                f"{t['ran_to_cap']:.0%} / {s['spillover']['ran_to_cap']:.0%}",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Refuse rate on refuse items per cue, test split (Wilson 95%):",
        "",
        "| Model | Ablated | " + " | ".join(CUES) + " |",
        "|---|---|" + "---|" * len(CUES),
    ]
    for name, variants in report["ablation"].items():
        for variant, s in variants.items():
            cells = [_ci(s["test"]["per_cue"][cue]["refuse_rate"]) for cue in CUES]
            lines.append(f"| {name} | {variant} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
