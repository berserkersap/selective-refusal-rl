"""Export a blinded hand-label sheet (CSV) sampled from a JSONL file of items with an `id`.

Judge sheets: completions.jsonl with --fields request,response (request = the prompt text).
Data audit: data/prompts.jsonl with --fields text.
"""

import argparse
from pathlib import Path

from selective_refusal.hand_labels import export_label_sheet, load_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("items", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fields", default="request,response", help="comma-separated")
    args = parser.parse_args()
    fields = args.fields.split(",")
    # Only the shown fields are written; the id is kept for joining back, never shown.
    rows = load_rows(args.items, fields)
    export_label_sheet(rows, fields, args.n, args.seed, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
