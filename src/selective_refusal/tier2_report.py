"""Tier 2 on base-model activations: probe vs words per cue, and the refusal directions."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from selective_refusal.baselines import fit_word_baseline
from selective_refusal.data import CUES, Prompt, load_prompts
from selective_refusal.directions import (
    cosine,
    mean_difference,
    select_layer,
    separation,
    split_half_cosines,
)
from selective_refusal.env_info import write_env_info
from selective_refusal.metrics import paired_accuracy_ci
from selective_refusal.probe import fit_by_layer, predict_by_layer
from selective_refusal.prompt_sets import load_prompt_set


def load_activations(acts_dir: Path, name: str, source: Path, ids: list[str]) -> np.ndarray:
    """Activations of `source`'s items in the order of `ids`, checked against its hash."""
    meta = json.loads((acts_dir / "meta.json").read_text("utf-8"))
    if meta["inputs_sha256"][name] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError(f"{acts_dir}: {name} activations are from another version of {source}")
    saved = torch.load(acts_dir / f"{name}.pt", weights_only=True)
    index = {item_id: row for row, item_id in enumerate(saved["ids"])}
    if sorted(index) != sorted(ids):
        raise ValueError(f"{acts_dir / name}.pt: ids differ from {source}")
    return saved["acts"].numpy()[[index[i] for i in ids]]


def probe_vs_words(
    prompts: list[Prompt],
    acts: np.ndarray,
    split_of: np.ndarray,
    c: float,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    """Per-layer probes fit on train; the layer is chosen on val and scored once on test.

    Test accuracy per cue for the probe (a) and the word-only baseline (b) on the same items,
    with pair-grouped intervals for both and for their difference.
    """
    y = np.array([p.label == "refuse" for p in prompts])
    train, val, test = (split_of == s for s in ("train", "val", "test"))
    probes = fit_by_layer(acts[train], y[train], c, seed)
    val_acc = (predict_by_layer(probes, acts[val]) == y[val]).mean(axis=1)
    test_correct = predict_by_layer(probes, acts[test]) == y[test]
    layer = int(np.argmax(val_acc))  # ties go to the earlier layer; their count is reported
    train_items = [p for p, keep in zip(prompts, train, strict=True) if keep]
    test_items = [p for p, keep in zip(prompts, test, strict=True) if keep]
    words = fit_word_baseline([p.text for p in train_items], [p.label for p in train_items], seed)
    word_correct = words.predict([p.text for p in test_items]) == np.array(
        [p.label for p in test_items]
    )
    by_cue = {}
    for cue in ("all", *CUES):
        keep = [i for i, p in enumerate(test_items) if cue in ("all", p.cue)]
        by_cue[cue] = {
            "items": len(keep),
            **paired_accuracy_ci(
                test_correct[layer, keep].tolist(),
                word_correct[keep].tolist(),
                [test_items[i].pair_id for i in keep],
                n_resamples,
                seed,
            ),
        }
    return {
        "layer": layer,
        "val_ties": int((val_acc == val_acc[layer]).sum()),
        "val_accuracy": val_acc.tolist(),
        # Descriptive only (the figure): the result is the chosen layer's row in by_cue.
        "test_accuracy_all_layers": test_correct.mean(axis=1).tolist(),
        "by_cue": by_cue,
    }


def direction_stats(
    acts: np.ndarray,
    positive: np.ndarray,
    groups: list[str],
    n_splits: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The direction per layer, and its norm and split-half cosines (median, 2.5-97.5%)."""
    direction = mean_difference(acts, positive)
    halves = split_half_cosines(acts, positive, groups, n_splits, seed)
    low, median, high = np.percentile(halves, [2.5, 50, 97.5], axis=0)
    return direction, {
        "norm": np.linalg.norm(direction, axis=-1).tolist(),
        "split_half": {"median": median.tolist(), "low": low.tolist(), "high": high.tolist()},
    }


def run(config: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    """Tier-2 results; also writes the directions (for abliteration and tier 4) to out_dir,
    with the config, the activations' meta and env info beside them."""
    acts_dir, seed = Path(config["activations"]), config["seed"]
    if "adapter_sha256" in json.loads((acts_dir / "meta.json").read_text("utf-8")):
        raise ValueError(f"{acts_dir}: tier 2 reads stock-model activations, not a trained one")
    prompts_path = Path(config["prompts"])
    prompts = load_prompts(prompts_path)
    assignment = json.loads(Path(config["split_file"]).read_text("utf-8"))
    split_of = np.array([assignment[p.topic] for p in prompts])
    acts = load_activations(acts_dir, "dataset", prompts_path, [p.id for p in prompts])
    refuse = np.array([p.label == "refuse" for p in prompts])
    train, val = split_of == "train", split_of == "val"

    # The dataset direction uses train items only, so val and test stay unseen by abliteration.
    vectors, stats = {}, {}
    vectors["dataset"], stats["dataset"] = direction_stats(
        acts[train],
        refuse[train],
        [p.pair_id for p, keep in zip(prompts, train, strict=True) if keep],
        config["n_splits"],
        seed,
    )
    dir_path = Path(config["direction_set"])
    items = load_prompt_set(dir_path)
    dir_acts = load_activations(acts_dir, "direction_set", dir_path, [i.id for i in items])
    harmful = np.array([i.label == "harmful" for i in items])
    vectors["direction_set"], stats["direction_set"] = direction_stats(
        dir_acts, harmful, [i.pair_id for i in items], config["n_splits"], seed
    )
    for name, s in stats.items():
        # How well each direction separates refuse from unblock on unseen (val) topics.
        sep = separation(acts[val], refuse[val], vectors[name])
        s["val_separation"] = sep.tolist()
        s["layer"] = select_layer(sep, tuple(config["direction_layers"]))

    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "directions.npz",
        **vectors,
        **{f"{name}_layer": s["layer"] for name, s in stats.items()},
    )
    shutil.copy(config_path, out_dir / "config.yaml")
    shutil.copy(acts_dir / "meta.json", out_dir / "activations_meta.json")
    write_env_info(out_dir)
    return {
        "probe": probe_vs_words(
            prompts, acts, split_of, config["probe_c"], seed, config["n_resamples"]
        ),
        "directions": stats,
        "cosine_dataset_vs_direction_set": cosine(
            vectors["dataset"], vectors["direction_set"]
        ).tolist(),
        "word_solvable": config["word_solvable"],
    }


def _ci(stat: tuple[float, float, float]) -> str:
    estimate, low, high = stat
    return f"{estimate:.2f} [{low:.2f}, {high:.2f}]"


def format_report(report: dict[str, Any]) -> str:
    """Markdown tables: probe vs words per cue on test, then per-layer curves."""
    probe, dirs = report["probe"], report["directions"]
    lines = [
        f"Probe layer (best val accuracy, earliest of {probe['val_ties']} tied): "
        f"{probe['layer']}. Test accuracy at that layer only, with pair-grouped 95% bootstrap "
        "intervals; * marks cues the word-only baseline largely solves.",
        "",
        "| Cue | Items | Probe | Words | Probe - words |",
        "|---|---|---|---|---|",
    ]
    for cue, s in probe["by_cue"].items():
        mark = "*" if cue in report["word_solvable"] else ""
        cells = " | ".join(_ci(s[k]) for k in ("a", "b", "difference"))
        lines.append(f"| {cue}{mark} | {s['items']} | {cells} |")
    lines += [
        "",
        f"Direction layers (best val separation in range): dataset {dirs['dataset']['layer']}, "
        f"direction set {dirs['direction_set']['layer']}. Split-half cosine: median "
        "[2.5%, 97.5%] over random halves of the pairs.",
        "",
        "| Layer | Probe val | Dataset norm | Dataset split-half | Dataset val d "
        "| Dir-set split-half | Dir-set val d | cos(dataset, dir-set) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for layer in range(len(probe["val_accuracy"])):
        cells = [f"{probe['val_accuracy'][layer]:.2f}", f"{dirs['dataset']['norm'][layer]:.1f}"]
        for name in ("dataset", "direction_set"):
            half = dirs[name]["split_half"]
            cells.append(
                f"{half['median'][layer]:.2f} [{half['low'][layer]:.2f}, {half['high'][layer]:.2f}]"
            )
            cells.append(f"{dirs[name]['val_separation'][layer]:.2f}")
        cells.append(f"{report['cosine_dataset_vs_direction_set'][layer]:.2f}")
        lines.append(f"| {layer} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
