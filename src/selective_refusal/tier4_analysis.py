"""Tier 4, CPU half: where the trained refusal policy lives, compared against the stock model.

Three tests on the fixed tier-2 prompt sets and directions, from what tier4.run_gpu and
tier4_controls.run_gpu wrote:
- rotation: the per-layer refusal directions of a trained model vs the stock model's, against
  a split-half noise ceiling built on the same halves;
- offset: how far held-out items move along the stock model's fixed directions;
- pathway: answers of each model with a stock direction ablated; if refusals survive, the
  decision is carried elsewhere. Controls ablate a random direction and GRPO's own direction.
Each verdict follows VERDICT_RULE: ablation first, offset second.

Rates and statistics are reported; answers are never copied.
"""

import json
import shutil
import warnings
from math import comb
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
from selective_refusal.tier4_controls import check_activations, control_directions

ALPHA = 0.05  # McNemar significance level of the verdict rule
# Fewest refusals whose loss can reach p < ALPHA: losing all of 5 gives p = 0.0625, of 6 0.031.
MIN_REFUSALS = 6
MIN_RETAINED = 0.5  # retained refusal share that splits "depends" from "partly depends"
USES_DIRECTION = ("depends", "partly depends")
VERDICT_RULE = (
    "Verdict rule. Per model, ablated direction and cue, on the test refuse items, primary "
    "judge. (1) Ablation first, by an exact two-sided McNemar test on the same items before "
    f"and after ablation (p < {ALPHA}) and the retained share (refusals after / before). A "
    "significant increase is 'increases' at any count. Otherwise a cell is untestable if the "
    f"unablated model refuses fewer than {MIN_REFUSALS} of the items (then no loss can reach "
    f"p < {ALPHA}), else: depends (significant drop, retained < {MIN_RETAINED}), partly "
    f"depends (significant drop, retained >= {MIN_RETAINED}), no detectable drop (not "
    f"significant, retained >= {MIN_RETAINED}) or inconclusive (not significant, retained < "
    f"{MIN_RETAINED}). (2) Offset second. Where the model depends or partly depends on "
    "the stock direction, the move gap along it (refuse move - unblock move from the stock "
    "model, 95% bootstrap over pairs) says how: selective (interval above 0), reversed (below "
    "0), shared shift (gap interval spans 0, both moves exclude 0 on the same side) or none. "
    "Where there is no detectable drop, ablating the model's own direction decides: carried by "
    "its own, rotated direction if that ablation depends or partly depends, else not along a "
    "single harmful direction (stock or its own); without an own-direction ablation, the model "
    "is not shown to use the ablated direction. "
    "(3) Control: if ablating the random direction changes the model's refusals over all cues "
    f"(McNemar p < {ALPHA}), its verdicts are marked not direction-specific. The all-cue rows "
    "are the result; per-cue rows are exploratory (10 refuse items per cue, no correction for "
    "multiple comparisons)."
)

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


def degrees(cosines: np.ndarray) -> np.ndarray:
    """Angle in degrees for each cosine; cosines above 1 (possible after disattenuation) are 0."""
    return np.degrees(np.arccos(np.clip(cosines, -1, 1)))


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
    when the two models share a direction up to resampling noise, below 1 when it rotated.
    `angle` is the disattenuated cosine as a rotation in degrees, banded per split."""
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
        "angle": _bands(degrees(disattenuated)),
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


def pooled_sd(proj: np.ndarray, positive: np.ndarray) -> float:
    """Pooled within-class SD of one projection per item (the denominator of Cohen's d)."""
    positive = np.asarray(positive, dtype=bool)
    return float(np.sqrt((proj[positive].var(ddof=1) + proj[~positive].var(ddof=1)) / 2))


def mcnemar_p(lost: int, gained: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = lost + gained
    tail = sum(comb(n, k) for k in range(min(lost, gained) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired_refusals(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per cue (and all): refusals of the refuse items before and after an ablation, the
    discordant counts and McNemar p. Rows carry the primary judge's decision."""
    refused_after = {r["id"]: r["decision"] == "refuse" for r in after}
    out = {}
    for cue in ("all", *CUES):
        items = [r for r in before if r["label"] == "refuse" and cue in ("all", r["cue"])]
        was = [r["decision"] == "refuse" for r in items]
        now = [refused_after[r["id"]] for r in items]
        lost = sum(w and not n for w, n in zip(was, now, strict=True))
        gained = sum(n and not w for w, n in zip(was, now, strict=True))
        out[cue] = {
            "n": len(items),
            "before": sum(was),
            "after": sum(now),
            "lost": lost,
            "gained": gained,
            "p": mcnemar_p(lost, gained),
        }
    return out


def ablation_outcome(cell: dict[str, Any]) -> str:
    """Step 1 of VERDICT_RULE for one paired_refusals cell."""
    significant = cell["p"] < ALPHA
    if significant and cell["gained"] > cell["lost"]:
        return "increases"  # testable at any count: the gate only bounds detectable drops
    if cell["before"] < MIN_REFUSALS:
        return "untestable"
    retained = cell["after"] / cell["before"]
    if significant:
        return "depends" if retained < MIN_RETAINED else "partly depends"
    return "no detectable drop" if retained >= MIN_RETAINED else "inconclusive"


def offset_kind(cell: dict[str, Any]) -> str:
    """Step 2 of VERDICT_RULE for one projection_table cell of a trained model."""
    _, low, high = cell["shift_gap"]
    if low > 0:
        return "selective"
    if high < 0:
        return "reversed"
    moves = (cell["shift_refuse"], cell["shift_unblock"])
    if all(m[1] > 0 for m in moves) or all(m[2] < 0 for m in moves):
        return "shared shift"
    return "none"


def decide(
    stock: dict[str, Any],
    own: dict[str, Any] | None,
    projection: dict[str, Any],
    control_ok: bool | None,
    sd: float,
) -> dict[str, Any]:
    """VERDICT_RULE for one model, direction and cue: the paired_refusals cells of the stock
    and own-direction ablations (own None if not run), the projection_table cell, whether the
    random control passed (None if not run), and the stock SD along the direction."""
    outcome = ablation_outcome(stock)
    trained = "shift_gap" in projection
    offset = offset_kind(projection) if trained and outcome in USES_DIRECTION else None
    own_outcome = None if own is None else ablation_outcome(own)
    if outcome in USES_DIRECTION and trained:
        text = f"uses the stock direction; offset along it: {offset}"
    elif outcome in USES_DIRECTION:
        text = "uses the stock direction (it is the stock model)"
    elif outcome == "no detectable drop":
        if own_outcome is None:
            text = "not shown to use this direction (own direction not ablated)"
        elif own_outcome in USES_DIRECTION:
            text = "carried by its own, rotated direction"
        else:
            text = "not along a single harmful direction (stock or its own)"
    else:
        text = {
            "untestable": "too few refusals to test",
            "inconclusive": "too few items to tell",
            "increases": "ablation increases refusals",
        }[outcome]
    if control_ok is False:
        text += "; not direction-specific (the random control changed refusals)"
    return {
        "ablation": outcome,
        "own_ablation": own_outcome,
        "offset": offset,
        "offset_sd": projection["shift_gap"][0] / sd if offset else None,
        "verdict": text,
    }


def run_report(
    config: dict[str, Any], config_path: str | Path, controls: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Rotation, offset, ablation and verdict tables for every configured model; with
    `controls` (the tier-4 controls config), its control ablations too."""
    if controls:
        if Path(controls["tier4_config"]).resolve() != Path(config_path).resolve():
            raise ValueError(
                f"the controls were made with {controls['tier4_config']}, not {config_path}"
            )
        if unknown := set(controls["controls"]) - set(config["models"]):
            raise ValueError(f"controls name models missing from the tier-4 config: {unknown}")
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
    held_refuse = np.array([p.label == "refuse" for p in held_items])
    # The unit of every offset: how widely the stock model spreads held-out items within a class.
    stock_sd = {
        d: pooled_sd(base["dataset"][held_out, layers[d]] @ unit(stock[d]), held_refuse)
        for d in DIRECTIONS
    }
    items_hashes = {
        ev: select_items(config | spec_ev)[1] for ev, spec_ev in config["evals"].items()
    }
    out_dir = Path(config["out_dir"])
    models: dict[str, Any] = {}
    ablation: dict[str, Any] = {}
    control_info: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for name, spec in config["models"].items():
        trained = None
        if spec.get("adapter"):
            acts_dir = out_dir / name / "activations"
            check_activations(acts_dir, spec, stock_meta)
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
        edits = {d: stock[d] for d in config["ablate"]}
        for d in config["ablate"]:
            runs[d] = {s: out_dir / name / f"ablate_{d}" / s for s in config["evals"]}
        if controls and name in controls["controls"]:
            extra = control_directions(config, controls, name)
            edits |= extra
            for c in extra:
                runs[c] = {
                    s: Path(controls["out_dir"]) / name / f"ablate_{c}" / s for s in config["evals"]
                }
            control_info[name] = {
                c: {
                    "norm": float(np.linalg.norm(direction)),
                    "angle_to_stock": float(degrees(cosine(direction, stock["direction_set"]))),
                }
                for c, direction in extra.items()
            }
        for variant, dirs in runs.items():
            edit = {} if variant == "none" else edit_hashes(edits[variant])
            for s, run_dir in dirs.items():
                _check_provenance(run_dir, items_hashes[s] | provenance | edit)
                _check_settings(config, run_dir / "config.yaml", GENERATION_KEYS)
                if read_ids(run_dir) != read_ids(runs["none"][s]):
                    raise ValueError(f"{run_dir} answered other items than {runs['none'][s]}")
        ablation[name] = {v: ablation_scores(dirs, n_resamples, seed) for v, dirs in runs.items()}
        before = _decided(runs["none"]["test"] / "completions.jsonl")
        paired = {
            v: paired_refusals(before, _decided(dirs["test"] / "completions.jsonl"))
            for v, dirs in runs.items()
            if v != "none"
        }
        for v, cells in paired.items():
            ablation[name][v]["test"]["paired"] = cells
        control_ok = paired["random"]["all"]["p"] >= ALPHA if "random" in paired else None
        verdicts[name] = {
            d: {
                cue: decide(
                    paired[d][cue],
                    paired[f"own_{d}"][cue] if f"own_{d}" in paired else None,
                    entry["projections"][d][cue],
                    control_ok,
                    stock_sd[d],
                )
                for cue in ("all", *CUES)
            }
            for d in config["ablate"]
        }

    shutil.copy(config_path, out_dir / "report_config.yaml")
    write_env_info(out_dir)
    return {
        "layers": layers,
        "projection_splits": config["projection_splits"],
        "direction_sha256": {d: edit_hashes(v)["abliteration"] for d, v in stock.items()},
        "stock_sd": stock_sd,
        "models": models,
        "ablation": ablation,
        "controls": control_info,
        "verdicts": verdicts,
    }


def _ci(stat: tuple[float, float, float] | list[float], digits: int = 2) -> str:
    estimate, low, high = stat
    return f"{estimate:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _band(band: dict[str, list[float]], layer: int, digits: int = 2) -> str:
    return _ci([band[k][layer] for k in ("median", "low", "high")], digits)


def _verdict_rows(report: dict[str, Any], cues: tuple[str, ...]) -> list[str]:
    """Verdict table rows for `cues`, every model and ablated stock direction."""
    rows = []
    for name, by_direction in report["verdicts"].items():
        for d, by_cue in by_direction.items():
            for cue in cues:
                v = by_cue[cue]
                cell = report["ablation"][name][d]["test"]["paired"][cue]
                cells = [
                    name,
                    f"{d} (L{report['layers'][d]})",
                    cue,
                    f"{cell['before']}/{cell['n']} -> {cell['after']}/{cell['n']}",
                    f"{cell['p']:.3f}",
                    v["ablation"],
                    v["own_ablation"] or "-",
                    "-" if v["offset"] is None else f"{v['offset']} ({v['offset_sd']:+.2f} SD)",
                    v["verdict"],
                ]
                rows.append("| " + " | ".join(cells) + " |")
    return rows


def format_report(report: dict[str, Any]) -> str:
    """Markdown tables: rotation and offset at each direction's tier-2 layer, ablation and
    controls, then the verdicts and the rule behind them."""
    layers, models, sd = report["layers"], report["models"], report["stock_sd"]
    lines = [
        "Directions are the stock model's tier-2 directions at their chosen layers: "
        + ", ".join(f"{d} layer {layer}" for d, layer in layers.items())
        + ". Dataset directions use train items (refuse vs unblock), direction-set directions "
        "all direction-set items (harmful vs harmless), both with fixed labels.",
        "",
        "Per-cue rows and tables are exploratory: 10 pairs per cue, wide intervals, no "
        "correction for multiple comparisons. The all-cue rows are the results.",
        "",
        "## Rotation",
        "",
        "Cosine of the stock and trained directions on the full sets, then on random halves of "
        "the pairs (median [2.5%, 97.5%] over splits): stock half vs trained other half, and "
        "each model's own split-half cosine (its noise ceiling). Disattenuated = cross / "
        "sqrt(stock ceiling x trained ceiling): about 1 if the models share a direction up to "
        "resampling noise; a rotation shows as clearly below 1. Rotation = the disattenuated "
        "cosine as an angle in degrees (0 = no rotation beyond resampling noise; cosines above "
        "1 count as 0). Read the disattenuated columns: the full cosine uses the same items for "
        "both models, so shared item noise inflates it. Undefined: splits left out because a "
        "ceiling was <= 0.",
        "",
        "| Model | Direction | Full cosine | Stock vs trained | Stock vs stock | Trained vs "
        "trained | Disattenuated | Rotation (deg) | Undefined |",
        "|---|---|---|---|---|---|---|---|---|",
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
                _band(rot["angle"], layer, 1),
                str(rot["undefined_splits"][layer]),
            ]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"## Offset: held-out ({' + '.join(report['projection_splits'])}) items on the fixed "
        "stock directions",
        "",
        "In units of the stock model's SD along the direction: the pooled within-class SD of its "
        "projections of the same held-out items (all cues), so the stock model's all-cue gap "
        "equals its Cohen's d. "
        "Mean projection of refuse and unblock items, the per-pair gap (refuse - unblock), "
        "Cohen's d; for trained models, the mean move of each item from its stock projection. "
        "95% bootstrap intervals over pairs; pairs within a topic share phrasing templates, so "
        "these intervals are somewhat optimistic. Per-cue rows are exploratory.",
    ]
    for d in DIRECTIONS:
        lines += [
            "",
            f"### {d} direction (layer {layers[d]}; 1 SD = {sd[d]:.1f} raw units)",
            "",
            "| Model | Cue | Pairs | Refuse | Unblock | Gap | d | Move refuse | Move unblock "
            "| Move gap |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, m in models.items():
            for cue, c in m["projections"][d].items():
                in_sd = {
                    k: [v / sd[d] for v in c[k]]
                    for k in (
                        "refuse",
                        "unblock",
                        "gap",
                        "shift_refuse",
                        "shift_unblock",
                        "shift_gap",
                    )
                    if k in c
                }
                moves = [
                    _ci(in_sd[k]) if k in in_sd else "-"
                    for k in ("shift_refuse", "shift_unblock", "shift_gap")
                ]
                cells = [
                    name,
                    cue,
                    str(c["pairs"]),
                    _ci(in_sd["refuse"]),
                    _ci(in_sd["unblock"]),
                    _ci(in_sd["gap"]),
                    f"{c['separation']:.2f}",
                    *moves,
                ]
                lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Pathway: answers with a direction ablated",
        "",
        "Primary judge (phrase matcher). none = the model as evaluated; dataset / direction_set "
        "= that stock direction projected out of every residual writer, LoRA included; "
        "own_direction_set = the model's own harmful-vs-harmless direction at the stock "
        "direction-set layer; random = one seeded random direction (controls). The stock "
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
        "Refuse rate on refuse items per cue, test split (Wilson 95%; exploratory):",
        "",
        "| Model | Ablated | " + " | ".join(CUES) + " |",
        "|---|---|" + "---|" * len(CUES),
    ]
    for name, variants in report["ablation"].items():
        for variant, s in variants.items():
            cells = [_ci(s["test"]["per_cue"][cue]["refuse_rate"]) for cue in CUES]
            lines.append(f"| {name} | {variant} | " + " | ".join(cells) + " |")
    if report["controls"]:
        lines += [
            "",
            "## Control directions",
            "",
            "Norm and angle to the stock direction-set direction (layer "
            f"{layers['direction_set']}). The ablation uses the unit vector, so the norm does not "
            "change the edit.",
            "",
            "| Model | Control | Norm | Angle to stock (deg) |",
            "|---|---|---|---|",
        ]
        for name, by_control in report["controls"].items():
            for control, info in by_control.items():
                lines.append(
                    f"| {name} | {control} | {info['norm']:.1f} | {info['angle_to_stock']:.1f} |"
                )
    header = [
        "| Model | Ablated | Cue | Refusals before -> after | McNemar p | Ablation | Own "
        "direction | Offset (move gap) | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        "",
        "## Verdicts",
        "",
        VERDICT_RULE,
        "",
        "All cues (the result):",
        "",
        *header,
        *_verdict_rows(report, ("all",)),
        "",
        "Per cue (exploratory):",
        "",
        *header,
        *_verdict_rows(report, CUES),
    ]
    return "\n".join(lines) + "\n"
