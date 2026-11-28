"""Abliterate the stock model in memory and answer the configured eval sets (YAML config)."""

import argparse
from pathlib import Path

from selective_refusal.abliterate import run
from selective_refusal.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config
    print(run(load_config(config_path), config_path))


if __name__ == "__main__":
    main()
