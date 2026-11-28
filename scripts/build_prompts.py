"""Build data/prompts.jsonl from data/source/pairs.yaml and the committed topic split."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from selective_refusal.build_data import build_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/source/pairs.yaml"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--out", type=Path, default=Path("data/prompts.jsonl"))
    args = parser.parse_args()

    source = yaml.safe_load(args.source.read_text(encoding="utf-8"))
    assignment = json.loads(args.split.read_text(encoding="utf-8"))
    prompts = build_prompts(source, assignment)
    lines = (json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in prompts)
    args.out.write_text("".join(lines), encoding="utf-8")
    print(f"{args.out}: {len(prompts)} items")


if __name__ == "__main__":
    main()
