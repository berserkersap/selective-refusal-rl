"""Tier 4 on the GPU for one model: activations on the fixed prompt sets, then answers with each
stock refusal direction ablated (YAML config, model name)."""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.tier4 import run_gpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("model", help="a key of the config's models")
    args = parser.parse_args()
    print(run_gpu(load_config(args.config), args.config, args.model))


if __name__ == "__main__":
    main()
