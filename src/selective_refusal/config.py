"""Experiment configs: one YAML file per experiment, each with an explicit seed."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment config and check that it pins an integer seed."""
    with Path(path).open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    seed = config.get("seed")
    # bool is a subclass of int, so `seed: true` would otherwise pass.
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"{path}: 'seed' must be an integer, got {seed!r}")
    return config
