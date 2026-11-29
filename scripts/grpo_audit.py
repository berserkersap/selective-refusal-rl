"""Blinded hand-label sheet of the chosen GRPO checkpoint's val and test answers (export), and
its agreement with every judge and with the reward's reading (score). YAML config."""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.grpo_audit import export, score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "score"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    print(export(config) if args.action == "export" else score(config))


if __name__ == "__main__":
    main()
