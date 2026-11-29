"""Draw one report figure (or all of them) as SVG from the results JSON files (YAML config)."""

import argparse
from pathlib import Path

from selective_refusal.config import load_config
from selective_refusal.figures import FIGURE_NAMES, build, save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("figure", choices=[*FIGURE_NAMES, "all"])
    args = parser.parse_args()
    config = load_config(args.config)
    names = FIGURE_NAMES if args.figure == "all" else (args.figure,)
    for name in names:
        print(save(build(name, config), Path(config["out_dir"]) / f"{name}.svg"))


if __name__ == "__main__":
    main()
