"""Tier 4 controls, GPU half: ablations that test the stock-direction ablations.

- own_direction_set: a trained model's own harmful-vs-harmless direction, built by tier 2's
  recipe from its tier-4 activations at the stock direction-set layer. If refusals that survive
  ablating the stock direction die here, the policy moved with the rotation.
- random: one seeded random direction, the same vector for every model, scaled to the stock
  direction-set direction's norm. Ablating it should change nothing; if it does, ablation
  effects are not direction-specific.

Kept apart from tier4.py so that adding controls never reruns the tier-4 GPU step. Edits happen
in memory only.
"""

import gc
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import set_seed

from selective_refusal.activations import load_activations
from selective_refusal.checkpoints import adapter_hashes
from selective_refusal.config import load_config
from selective_refusal.directions import mean_difference
from selective_refusal.env_info import write_env_info
from selective_refusal.generate import select_items, write_completions
from selective_refusal.prompt_sets import load_prompt_set
from selective_refusal.tier4 import (
    ablate_,
    check_selected,
    edit_hashes,
    load_evaluated,
    stock_directions,
)


def check_activations(acts_dir: Path, spec: dict[str, Any], stock_meta: dict[str, Any]) -> None:
    """Raise unless `acts_dir` holds activations of `spec`'s current adapters on the same model
    snapshot as the stock activations."""
    meta = json.loads((acts_dir / "meta.json").read_text("utf-8"))
    if meta["model_revision"] != stock_meta["model_revision"]:
        raise ValueError(f"{acts_dir}: activations are from another snapshot of the model")
    if meta.get("adapters_sha256") != adapter_hashes(spec, spec["adapter"]):
        raise ValueError(f"{acts_dir}: activations are from other adapters than the config's")


def own_direction(config: dict[str, Any], name: str, layer: int) -> np.ndarray:
    """Trained model `name`'s harmful-minus-harmless mean difference at `layer`, from the
    activations tier4.run_gpu saved for it."""
    spec = config["models"][name]
    if not spec.get("adapter"):
        raise ValueError(f"{name} has no adapter: its own direction is the stock direction")
    acts_dir = Path(config["out_dir"]) / name / "activations"
    stock_meta = json.loads((Path(config["base_activations"]) / "meta.json").read_text("utf-8"))
    check_activations(acts_dir, spec, stock_meta)
    source = Path(config["direction_set"])
    items = load_prompt_set(source)
    acts = load_activations(acts_dir, "direction_set", source, [i.id for i in items])
    return mean_difference(acts[:, layer], np.array([i.label == "harmful" for i in items]))


def random_direction(reference: np.ndarray, seed: int) -> np.ndarray:
    """A standard-normal direction with `reference`'s norm, shape and dtype."""
    # NumPy's generator stream can change between versions; uv.lock pins it, and the edit hash
    # in each run's provenance catches any drift.
    vector = np.random.default_rng(seed).standard_normal(reference.shape)
    return (vector * (np.linalg.norm(reference) / np.linalg.norm(vector))).astype(reference.dtype)


def control_directions(
    config: dict[str, Any], controls: dict[str, Any], name: str
) -> dict[str, np.ndarray]:
    """The control directions configured for model `name`, by control name."""
    if name not in config["models"] or name not in controls["controls"]:
        raise ValueError(f"{name} must be a model of the tier-4 config with configured controls")
    stock, layers = stock_directions(config)
    directions = {}
    for control in controls["controls"][name]:
        if control == "own_direction_set":
            directions[control] = own_direction(config, name, layers["direction_set"])
        elif control == "random":
            directions[control] = random_direction(stock["direction_set"], controls["seed"])
        else:
            raise ValueError(f"unknown control {control!r}; use own_direction_set or random")
    return directions


def run_gpu(controls: dict[str, Any], controls_path: str | Path, name: str) -> Path:
    """Answers of model `name` to every tier-4 eval set with each of its control directions
    ablated. Generation settings come from the tier-4 config, whose copy goes into each answer
    folder, so tier4_analysis checks these runs exactly like the stock-direction ones.

    Writes <out_dir>/<name>/ablate_<control>/<eval>/.
    """
    config_path = Path(controls["tier4_config"])
    config = load_config(config_path)
    set_seed(config["seed"])
    directions = control_directions(config, controls, name)  # validates `name` first
    spec = config["models"][name]
    if spec.get("adapter"):
        check_selected(spec)
    evals = {ev: select_items(config | spec_ev) for ev, spec_ev in config["evals"].items()}
    provenance = adapter_hashes(spec, spec.get("adapter"))
    out_dir = Path(controls["out_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for control, direction in directions.items():
        model, tokenizer = load_evaluated(config, spec)  # fresh copy: edits must not stack
        ablate_(model, direction)
        for ev, (items, hashes) in evals.items():
            write_completions(
                model,
                tokenizer,
                items,
                hashes | provenance | edit_hashes(direction),
                config | config["evals"][ev],
                config_path,
                out_dir / f"ablate_{control}" / ev,
            )
        del model
        gc.collect()  # free this copy before the next loads: two would not fit in 8 GB
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    shutil.copy(controls_path, out_dir / "config.yaml")
    write_env_info(out_dir)
    return out_dir
