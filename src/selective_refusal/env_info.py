"""Snapshot of hardware and software versions, saved next to every experiment's results."""

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

PACKAGES = ("torch", "transformers", "peft", "trl", "accelerate", "datasets", "scikit-learn")
# git runs from here so the recorded commit is this repo's, whatever the caller's cwd.
_PACKAGE_DIR = Path(__file__).resolve().parent


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    """Stripped stdout ("" if empty), or None if the command is missing or fails."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=10, check=True, cwd=cwd
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return result.stdout.strip()


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _gpu_info() -> dict[str, Any] | None:
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return {
        "name": props.name,
        "total_memory_gib": round(props.total_memory / 2**30, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        # One line per GPU; the experiments use device 0.
        "driver_version": driver.splitlines()[0] if driver else None,
    }


def collect_env_info() -> dict[str, Any]:
    """Return GPU, driver, CUDA, package versions and the git commit as a JSON-safe dict."""
    commit = _run(["git", "rev-parse", "HEAD"], cwd=_PACKAGE_DIR) or None
    status = _run(["git", "status", "--porcelain"], cwd=_PACKAGE_DIR) if commit else None
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: _package_version(name) for name in PACKAGES},
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "gpu": _gpu_info(),
        "git_commit": commit,
        # None when status itself failed: unknown is not the same as clean.
        "git_dirty": None if status is None else status != "",
    }


def write_env_info(out_dir: str | Path) -> Path:
    """Write `env_info.json` into `out_dir` (created if needed) and return its path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "env_info.json"
    path.write_text(json.dumps(collect_env_info(), indent=2) + "\n", encoding="utf-8")
    return path
