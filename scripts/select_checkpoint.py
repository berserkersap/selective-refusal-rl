"""Choose a trained checkpoint on val by the fixed rule and copy its adapter out (YAML config)."""

import argparse
from pathlib import Path

from selective_refusal.checkpoints import select
from selective_refusal.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config
    print(select(load_config(config_path), config_path))


if __name__ == "__main__":
    main()
