"""Reproducibility manifest for revision outputs."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def _command(arguments, cwd):
    try:
        return subprocess.check_output(arguments, cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_manifest(config, *, synthetic: bool, command: list[str]):
    root = Path(config["repo_root"])
    packages = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "PyYAML",
        "torch",
        "pyod",
        "dtaidistance",
        "numba",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    gpu = _command(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        root,
    )
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _command(["git", "rev-parse", "HEAD"], root),
        "git_dirty": bool(_command(["git", "status", "--porcelain"], root)),
        "synthetic": bool(synthetic),
        "command": command,
        "seeds": {"global": config["seed"], "folds": config["fold_seeds"]},
        "configuration": config,
        "dependencies": packages,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version,
            "gpu": gpu.splitlines() if gpu else [],
        },
    }


def write_manifest(path: Path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
