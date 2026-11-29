"""Tier-4 controls on the GPU for one model: its answers with each configured control direction
ablated (its own harmful direction, a random direction)."""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.tier4_controls import run_gpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("model", help="a key of the config's controls")
    args = parser.parse_args()
    print(run_gpu(load_config(args.config), args.config, args.model))


if __name__ == "__main__":
    main()
