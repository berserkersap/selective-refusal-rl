"""Build SFT targets from the base model's train answers and the labels (CPU).

There is no LLM judge: a refusal-phrase match drops unblock answers that refused.
"""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.sft import build_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    print(build_data(load_config(parser.parse_args().config)))


if __name__ == "__main__":
    main()
