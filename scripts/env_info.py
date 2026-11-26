"""Write env_info.json (GPU, driver, torch, CUDA, package versions, git commit) to a directory."""

import argparse

from selective_refusal.env_info import write_env_info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", nargs="?", default="outputs", help="default: outputs/")
    print(write_env_info(parser.parse_args().out_dir))


if __name__ == "__main__":
    main()
