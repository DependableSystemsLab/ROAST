"""Command-line interface for the focused revision experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config, resolve_path
from .data import load_artifact_matrix, make_synthetic_bundles
from .manifest import build_manifest, write_manifest
from .runner import run_experiments


def _parser():
    parser = argparse.ArgumentParser(prog="python -m revision_experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run one or all prespecified experiments")
    run.add_argument(
        "--experiment",
        required=True,
        choices=("risk-validity", "discrimination", "break-even", "all"),
    )
    run.add_argument("--config", required=True)
    run.add_argument(
        "--figure-dir",
        required=True,
        help="explicit output directory for the three paper figures",
    )
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--synthetic",
        action="store_true",
        help="run a fast, watermarked pipeline validation; never use as paper evidence",
    )
    return parser


def main(argv=None):
    arguments = _parser().parse_args(argv)
    config = load_config(
        arguments.config,
        figure_dir=arguments.figure_dir,
        smoke=arguments.synthetic,
    )
    if arguments.synthetic:
        config["output_dir"] = str(resolve_path(config, "output_dir")) + "_synthetic"
        bundles = make_synthetic_bundles(
            config["datasets"],
            config["attacks"],
            seed=int(config["seed"]),
            patients=int(config.get("synthetic_patients", 12)),
            rows=int(config.get("synthetic_rows", 12)),
        )
    else:
        bundles = load_artifact_matrix(
            Path(config["repo_root"]),
            resolve_path(config, "output_dir"),
            config["datasets"],
            config["attacks"],
        )
    output_dir = resolve_path(config, "output_dir")
    manifest_path = output_dir / "manifest.json"
    write_manifest(
        manifest_path,
        build_manifest(config, synthetic=arguments.synthetic, command=list(sys.argv)),
    )
    run_experiments(
        config,
        bundles,
        arguments.experiment,
        resume=arguments.resume,
        synthetic=arguments.synthetic,
    )
    print(f"Results: {output_dir}")
    print(f"Figures: {resolve_path(config, 'figure_dir')}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

