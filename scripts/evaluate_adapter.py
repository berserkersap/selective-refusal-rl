"""Answer the configured eval sets with a trained adapter on the stock model (YAML config)."""

import argparse
from pathlib import Path

from selective_refusal.checkpoints import generate_evals
from selective_refusal.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config
    print(generate_evals(load_config(config_path), config_path))


if __name__ == "__main__":
    main()
