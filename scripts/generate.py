"""Generate greedy completions for one split of the prompt set, as configured in a YAML file."""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.generate import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config
    print(run(load_config(config_path), config_path))


if __name__ == "__main__":
    main()
