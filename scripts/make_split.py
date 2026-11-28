"""Write the topic -> split map for the prompt set, as configured in a YAML file.

The split is computed from the source slots, so it never depends on data/prompts.jsonl (which
is built from the split).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from selective_refusal.build_data import source_prompts
from selective_refusal.config import load_config
from selective_refusal.data import split_by_topic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    config = load_config(parser.parse_args().config)

    source = yaml.safe_load(Path(config["source"]).read_text(encoding="utf-8"))
    prompts = source_prompts(source)
    assignment = split_by_topic(
        prompts, config["n_test_topics"], config["n_val_topics"], config["seed"]
    )
    out = Path(config["out"])
    out.write_text(json.dumps(dict(sorted(assignment.items())), indent=2) + "\n", encoding="utf-8")
    items = Counter(assignment[p.topic] for p in prompts)
    print(f"{out}: " + ", ".join(f"{s} {items[s]} items" for s in ("train", "val", "test")))


if __name__ == "__main__":
    main()
