"""Results tables for every compared model, from their judged answers (YAML config)."""

import argparse
import json
import shutil
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.env_info import write_env_info
from selective_refusal.eval_report import format_report, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config
    config = load_config(config_path)
    report = run(config)
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = format_report(report)
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    shutil.copy(config_path, out_dir / "config.yaml")
    write_env_info(out_dir)
    print(markdown)


if __name__ == "__main__":
    main()
