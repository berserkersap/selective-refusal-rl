"""Write the word-only shortcut report (Markdown and JSON) for the prompt set."""

import argparse
import json
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.data import load_prompts
from selective_refusal.shortcuts import format_report, shortcut_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = load_config(parser.parse_args().config)

    prompts = load_prompts(config["prompts"])
    assignment = json.loads(Path(config["split_file"]).read_text(encoding="utf-8"))
    report = shortcut_report(prompts, assignment, config["seed"], config["top_k"])
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shortcuts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = format_report(report)
    (out_dir / "shortcuts.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
