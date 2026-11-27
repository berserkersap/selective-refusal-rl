"""Judge one or more completions.jsonl files with the judge model a YAML config names."""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.judge_completions import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("completions", type=Path, nargs="+")
    args = parser.parse_args()
    for path in run(load_config(args.config), args.config, args.completions):
        print(path)


if __name__ == "__main__":
    main()
