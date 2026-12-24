"""Configuration loading and prespecification checks."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


EXPECTED = {
    "datasets": ["OhioT1DM", "MIMIC", "PhysioNetCinC"],
    "attacks": ["URET", "FGSM", "PGD", "CW"],
    "detectors": ["KNN", "OneClassSVM", "MADGAN", "DeepSVDD", "LSTMAE"],
    "strategies": ["all_benign", "roast"],
}


def load_config(path: Path | str, *, figure_dir: Path | str | None = None, smoke=False):
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config = deepcopy(config)
    config["config_path"] = str(path)
    config["repo_root"] = str(path.parent)
    if figure_dir is not None:
        config["figure_dir"] = str(Path(figure_dir).resolve())
    for key, expected in EXPECTED.items():
        if list(config.get(key, [])) != expected:
            raise ValueError(f"{key} must be the prespecified ordered list {expected}")
    if int(config.get("outer_folds", 0)) != 5:
        raise ValueError("the confirmatory configuration requires five outer folds")
    if int(config.get("bootstrap_iterations", 0)) != 10_000 and not smoke:
        raise ValueError("the confirmatory configuration requires 10,000 bootstrap iterations")
    if float(config.get("target_prevalence", 0)) != 0.05:
        raise ValueError("target prevalence must remain prespecified at 5%")
    if float(config.get("max_fpr", -1)) != 0.05:
        raise ValueError("the secondary operating point must remain at 5% FPR")
    if smoke:
        config["bootstrap_iterations"] = min(int(config["bootstrap_iterations"]), 200)
        config["synthetic_patients"] = min(int(config.get("synthetic_patients", 12)), 12)
        config["synthetic_rows"] = max(int(config.get("synthetic_rows", 12)), 12)
        for name in ("MADGAN", "DeepSVDD", "LSTMAE"):
            config["detector_parameters"][name]["epochs"] = 1
            config["detector_parameters"][name]["device"] = "cpu"
        config["detector_parameters"]["MADGAN"]["hidden_size"] = 8
        config["detector_parameters"]["KNN"]["allow_fallback"] = True
        config["detector_parameters"]["DeepSVDD"]["allow_fallback"] = True
    return config


def resolve_path(config, key: str):
    value = Path(config[key])
    if value.is_absolute():
        return value
    return Path(config["repo_root"]) / value
