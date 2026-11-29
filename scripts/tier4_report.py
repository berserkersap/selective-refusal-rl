"""Tier-4 report: rotation, offset, ablation and verdict tables for the stock and trained
models, with the control ablations if a controls config is given."""

import argparse
import json
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.tier4_analysis import format_report, run_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--controls", type=Path, help="tier-4 controls config")
    args = parser.parse_args()
    config_path = args.config
    config = load_config(config_path)
    controls = load_config(args.controls) if args.controls else None
    report = run_report(config, config_path, controls)
    out_dir = Path(config["out_dir"])
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = format_report(report)
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
