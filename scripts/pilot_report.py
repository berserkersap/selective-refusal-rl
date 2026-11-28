"""Pilot report: per-model decision rates, judge agreement, letter mass and, given a filled
hand-label sheet, each judge's agreement with the hand labels (Markdown)."""

import argparse
from pathlib import Path

from selective_refusal.pilot_report import run_report

JUDGES = ["qwen3", "gemma3"]


def _versions(parser: argparse.ArgumentParser, specs: list[str] | None) -> dict[str, str]:
    versions: dict[str, str] = {}
    for spec in specs or ["current=."]:
        name, sep, subdir = spec.partition("=")
        if not sep or not name or name in versions:
            parser.error(f"--verdicts {spec!r}: need a unique VERSION=SUBDIR")
        versions[name] = subdir
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path, help="holds one run directory per policy model")
    parser.add_argument(
        "--verdicts",
        action="append",
        metavar="VERSION=SUBDIR",
        help="judge-prompt version and its verdicts' subdirectory of each run (repeatable)",
    )
    parser.add_argument("--sheet", type=Path, help="filled blinded hand-label sheet")
    parser.add_argument("--sheet-n", type=int, default=100, help="--n the sheet was exported with")
    parser.add_argument("--sheet-seed", type=int, default=0, help="--seed it was exported with")
    args = parser.parse_args()
    versions = _versions(parser, args.verdicts)
    markdown = run_report(
        args.pilot_dir, JUDGES, versions, args.sheet, args.sheet_n, args.sheet_seed
    )
    (args.pilot_dir / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
