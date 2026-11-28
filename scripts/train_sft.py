"""Train the SFT LoRA adapter on the examples written by build_sft_data.py."""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.sft import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config
    print(train(load_config(config_path), config_path))


if __name__ == "__main__":
    main()
