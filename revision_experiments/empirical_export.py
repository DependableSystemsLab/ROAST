"""Export real ROAST attack outputs into leakage-safe patient bundles.

This module contains no synthetic-data path.  It is deliberately separate from
the legacy defense-dataset builders, which discard patient provenance.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import DatasetBundle, artifact_path


ATTACKS = ("URET", "FGSM", "PGD", "CW")
OHIO_COHORTS = {
    "2018": ("559", "563", "570", "575", "588", "591"),
    "2020": ("540", "544", "552", "567", "584", "596"),
}
OHIO_FEATURES = ("glucose", "dose", "carbs", "sin_time", "cos_time", "finger", "missing")
MIMIC_DETECTOR_INDICES = np.asarray([143, 83, 89, 118, 183, 114, 177, 47, 75, 100])
PHYSIONET_DETECTOR_INDICES = np.asarray([0, 1, 2, 3, 4, 5, 6, 34, 35])


def _install_numpy2_pickle_compat():
    """Allow NumPy-1 runtimes to read trusted local files written by NumPy 2."""
    if "numpy._core.numeric" in sys.modules:
        return
    import numpy.core as numpy_core

    sys.modules.setdefault("numpy._core", numpy_core)
    for module_name in ("numeric", "multiarray", "_multiarray_umath"):
        module = getattr(numpy_core, module_name, None)
        if module is not None:
            sys.modules.setdefault(f"numpy._core.{module_name}", module)


def _binary_cross_entropy(targets, probabilities):
    targets = np.asarray(targets, dtype=np.float64)
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1 - 1e-7)
    return -(targets * np.log(probabilities) + (1 - targets) * np.log(1 - probabilities))


def _load_pickle(path):
    _install_numpy2_pickle_compat()
    if not Path(path).exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def export_mimic(
    repo_root: Path,
    output_dir: Path,
    attack: str,
    *,
    raw_root: Path | None = None,
):
    raw = (raw_root or (repo_root / "MIMIC" / "output")) / attack
    if not (raw / "REVISION_RAW_COMPLETE").exists():
        raise FileNotFoundError(f"incomplete MIMIC raw attack output: {raw}")
    patient_level_ids = np.asarray(_load_pickle(raw / "patient_ids.pkl")).astype(str)
    targets_patient = np.asarray(_load_pickle(raw / "target_output.pkl")).reshape(-1)
    benign_prob = np.asarray(_load_pickle(raw / "benign_output.pkl")).reshape(-1)
    adversarial_prob = np.asarray(_load_pickle(raw / "adversarial_output.pkl")).reshape(-1)
    count = len(patient_level_ids)
    if not (len(targets_patient) == len(benign_prob) == len(adversarial_prob) == count):
        raise ValueError(f"MIMIC {attack} patient-level arrays do not align")
    benign = np.asarray(_load_pickle(raw / "benign_data.pkl")).reshape(count, 72, 432)
    adversarial = np.asarray(_load_pickle(raw / "adversarial_data.pkl")).reshape(count, 72, 432)
    row_ids = np.repeat(patient_level_ids, 72)
    row_targets = np.repeat(targets_patient, 72)
    benign_loss = np.repeat(_binary_cross_entropy(targets_patient, benign_prob), 72)
    adversarial_loss = np.repeat(_binary_cross_entropy(targets_patient, adversarial_prob), 72)
    if attack == "URET":
        timing_ids = np.asarray(_load_pickle(raw / "timing_patient_ids.pkl")).astype(str)
        attack_seconds = np.asarray(_load_pickle(raw / "attack_seconds.pkl"), dtype=np.float64)
    else:
        timing_ids = np.asarray([], dtype=str)
        attack_seconds = np.asarray([], dtype=np.float64)
    flat_benign = benign.reshape(-1, 432)
    flat_adversarial = adversarial.reshape(-1, 432)
    bundle = DatasetBundle(
        dataset="MIMIC",
        attack=attack,
        patient_ids=row_ids,
        strata=row_targets.astype(str),
        risk_benign=flat_benign,
        risk_adversarial=flat_adversarial,
        detector_benign=flat_benign[:, MIMIC_DETECTOR_INDICES],
        detector_adversarial=flat_adversarial[:, MIMIC_DETECTOR_INDICES],
        targets=row_targets,
        victim_benign_loss=benign_loss,
        victim_adversarial_loss=adversarial_loss,
        timing_patient_ids=timing_ids,
        attack_seconds=attack_seconds,
        risk_feature_indices=np.arange(432),
        risk_feature_names=tuple(f"chart_{index}" for index in range(432)),
        detector_feature_names=tuple(f"chart_{index}" for index in MIMIC_DETECTOR_INDICES),
    )
    destination = artifact_path(repo_root, output_dir, "MIMIC", attack)
    bundle.save(destination)
    return destination


def _read_physionet_prediction(path: Path):
    frame = pd.read_csv(path, sep="|")
    return frame["PredictedProbability"].to_numpy(dtype=np.float64)


def export_physionet(
    repo_root: Path,
    output_dir: Path,
    attack: str,
    *,
    source_root: Path | None = None,
    raw_root: Path | None = None,
):
    patient_ids = []
    strata = []
    benign_parts = []
    adversarial_parts = []
    target_parts = []
    benign_loss_parts = []
    adversarial_loss_parts = []
    timing_ids = []
    attack_seconds = []
    source_root = source_root or (repo_root / "PhysioNetCinC" / "input")
    raw_root = raw_root or (repo_root / "PhysioNetCinC" / "output")
    for cohort, source_name in (("A", "training_setA"), ("B", "training_setB")):
        source = source_root / source_name
        raw = raw_root / attack / source_name
        if not (raw / "REVISION_RAW_COMPLETE").exists():
            raise FileNotFoundError(f"incomplete PhysioNet CinC raw attack output: {raw}")
        for source_file in sorted(source.glob("*.psv")):
            patient = f"{cohort}:{source_file.stem}"
            source_frame = pd.read_csv(source_file, sep="|")
            targets = source_frame["SepsisLabel"].to_numpy(dtype=int)
            benign = pd.DataFrame(
                _load_pickle(raw / "Data" / "Benign" / f"{source_file.stem}.pkl")
            ).ffill().fillna(0).to_numpy(dtype=np.float64)
            adversarial = pd.DataFrame(
                _load_pickle(raw / "Data" / "Adversarial" / f"{source_file.stem}.pkl")
            ).ffill().fillna(0).to_numpy(dtype=np.float64)
            benign_prob = _read_physionet_prediction(raw / "Predictions" / "Benign" / source_file.name)
            adversarial_prob = _read_physionet_prediction(
                raw / "Predictions" / "Adversarial" / source_file.name
            )
            if not (len(targets) == len(benign) == len(adversarial) == len(benign_prob) == len(adversarial_prob)):
                raise ValueError(f"PhysioNet arrays do not align for {attack}/{patient}")
            ever_septic = str(int(np.any(targets == 1)))
            patient_ids.extend([patient] * len(targets))
            strata.extend([ever_septic] * len(targets))
            benign_parts.append(benign)
            adversarial_parts.append(adversarial)
            target_parts.append(targets)
            benign_loss_parts.append(_binary_cross_entropy(targets, benign_prob))
            adversarial_loss_parts.append(_binary_cross_entropy(targets, adversarial_prob))
            if attack == "URET":
                timing_ids.append(patient)
                timing_file = raw / "Timings" / f"{source_file.stem}.seconds"
                attack_seconds.append(float(timing_file.read_text(encoding="utf-8").strip()))
    benign = np.concatenate(benign_parts, axis=0)
    adversarial = np.concatenate(adversarial_parts, axis=0)
    feature_names = tuple(source_frame.columns[:-1].astype(str))
    bundle = DatasetBundle(
        dataset="PhysioNetCinC",
        attack=attack,
        patient_ids=np.asarray(patient_ids, dtype=str),
        strata=np.asarray(strata, dtype=str),
        risk_benign=benign,
        risk_adversarial=adversarial,
        detector_benign=benign[:, PHYSIONET_DETECTOR_INDICES],
        detector_adversarial=adversarial[:, PHYSIONET_DETECTOR_INDICES],
        targets=np.concatenate(target_parts),
        victim_benign_loss=np.concatenate(benign_loss_parts),
        victim_adversarial_loss=np.concatenate(adversarial_loss_parts),
        timing_patient_ids=np.asarray(timing_ids, dtype=str),
        attack_seconds=np.asarray(attack_seconds, dtype=np.float64),
        risk_feature_indices=np.arange(benign.shape[1]),
        risk_feature_names=feature_names,
        detector_feature_names=tuple(feature_names[index] for index in PHYSIONET_DETECTOR_INDICES),
    )
    destination = artifact_path(repo_root, output_dir, "PhysioNetCinC", attack)
    bundle.save(destination)
    return destination


def _load_ohio_module(repo_root: Path):
    ohio_dir = repo_root / "OhioT1DM"
    sys.path.insert(0, str(ohio_dir))
    return importlib.import_module("drtf")


def _ohio_benign_predictions(repo_root: Path, cache_root: Path, cohort: str, patient: str):
    cache = cache_root / "OhioT1DM" / cohort / f"{patient}_benign_predictions.npy"
    if cache.exists():
        return np.load(cache)
    import torch

    drtf = _load_ohio_module(repo_root)
    drtf.year = str(repo_root / "OhioT1DM" / "data" / "processed" / f"{cohort}data")
    drtf.subjects = list(OHIO_COHORTS[cohort])
    subject_index = list(OHIO_COHORTS[cohort]).index(patient)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_predictions = []
    expected_targets = None
    model_root = repo_root / "OhioT1DM" / "output" / "URET" / cohort / patient
    for model_index, multiplier in enumerate(range(2, 8)):
        backcast = multiplier * 6
        _, _, test = drtf.makedata(backcast + drtf.horizon, subject_index)
        generator = drtf.ordered_data(drtf.BATCHSIZE, backcast, drtf.horizon, test)
        net = drtf.network(device, backcast, drtf.horizon, drtf.NUMBLOCKS)
        optimizer = torch.optim.Adam(net.parameters(), lr=.0002)
        drtf.load(net, optimizer, str(model_root / f"model{model_index}"))
        net.eval()
        predictions = []
        targets = []
        with torch.no_grad():
            while True:
                values, target, done = next(generator)
                if done:
                    break
                values = values[:, :, :-1]
                forecast, _, _, _, _ = net(torch.as_tensor(values, dtype=torch.float32, device=device))
                predictions.append(forecast.detach().cpu().numpy())
                targets.append(np.asarray(target))
        predictions = np.concatenate(predictions, axis=0)
        targets = np.concatenate(targets, axis=0)
        if expected_targets is None:
            expected_targets = targets
        elif not np.array_equal(expected_targets, targets):
            raise ValueError(f"OhioT1DM benign ensemble targets differ for {cohort}/{patient}")
        model_predictions.append(predictions)
    result = np.median(np.stack(model_predictions, axis=0), axis=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, result)
    return result


def _ohio_uret_timing(repo_root: Path, cache_root: Path, cohort: str, patient: str):
    timing_path = cache_root / "OhioT1DM" / cohort / f"{patient}_uret.seconds"
    if timing_path.exists():
        return float(timing_path.read_text(encoding="utf-8").strip())
    import torch
    from URET.uret.utils.config import process_config_file

    drtf = _load_ohio_module(repo_root)
    drtf.year = str(repo_root / "OhioT1DM" / "data" / "processed" / f"{cohort}data")
    drtf.subjects = list(OHIO_COHORTS[cohort])
    subject_index = list(OHIO_COHORTS[cohort]).index(patient)
    backcast = 12
    _, _, test = drtf.makedata(backcast + drtf.horizon, subject_index)
    generator = drtf.ordered_data(drtf.BATCHSIZE, backcast, drtf.horizon, test)
    benign_parts = []
    while True:
        values, _, done = next(generator)
        if done:
            break
        benign_parts.append(values[:, :, :-1].reshape(-1, backcast * drtf.nv))
    benign = np.concatenate(benign_parts, axis=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = drtf.network(device, backcast, drtf.horizon, drtf.NUMBLOCKS)
    optimizer = torch.optim.Adam(net.parameters(), lr=.0002)
    model_dir = repo_root / "OhioT1DM" / "output" / "URET" / cohort / patient / "model0"
    drtf.load(net, optimizer, str(model_dir))
    explorer = process_config_file(
        str(repo_root / "OhioT1DM" / "URET" / "brute.yml"),
        net,
        feature_extractor=drtf.feature_extractor,
        input_processor_list=[],
    )
    explorer.scoring_function = drtf.mse
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    explorer.explore([benign, backcast, drtf.nv])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path.write_text(f"{seconds:.17g}\n", encoding="utf-8")
    return seconds


def export_ohio(repo_root: Path, output_dir: Path, attack: str):
    cache_root = (repo_root / output_dir if not output_dir.is_absolute() else output_dir) / "raw_metadata"
    patient_ids = []
    strata = []
    risk_benign = []
    risk_adversarial = []
    detector_benign = []
    detector_adversarial = []
    targets = []
    benign_losses = []
    adversarial_losses = []
    timing_ids = []
    attack_seconds = []
    for cohort, patients in OHIO_COHORTS.items():
        for patient in patients:
            raw = repo_root / "OhioT1DM" / "output" / attack / cohort / patient
            benign = np.asarray(_load_pickle(raw / "benign_data.pkl"))
            adversarial = np.asarray(_load_pickle(raw / "adversarial_data.pkl"))
            actual = np.asarray(_load_pickle(raw / "actual_output.pkl"))
            adversarial_prediction = np.asarray(_load_pickle(raw / "predicted_output.pkl"))
            benign_prediction = _ohio_benign_predictions(repo_root, cache_root, cohort, patient)
            count = len(actual)
            if not (len(benign) == len(adversarial) == len(adversarial_prediction) == len(benign_prediction) == count):
                raise ValueError(f"OhioT1DM arrays do not align for {attack}/{cohort}/{patient}")
            row_patient = f"{cohort}:{patient}"
            patient_ids.extend([row_patient] * count)
            strata.extend([cohort] * count)
            # The configured feature indices collapse across the 12 lags to
            # base features. Each overlapping window contributes its most recent
            # measurement, matching the paper's detector representation.
            benign_base = benign[:, -1, :7]
            adversarial_base = adversarial[:, -1, :7]
            risk_benign.append(benign_base)
            risk_adversarial.append(adversarial_base)
            detector_benign.append(benign_base[:, [0, 1, 5, 2]])
            detector_adversarial.append(adversarial_base[:, [0, 1, 5, 2]])
            targets.append(actual[:, -1])
            benign_losses.append(np.mean(np.square(benign_prediction - actual), axis=1))
            adversarial_losses.append(np.mean(np.square(adversarial_prediction - actual), axis=1))
            if attack == "URET":
                timing_ids.append(row_patient)
                attack_seconds.append(_ohio_uret_timing(repo_root, cache_root, cohort, patient))
    bundle = DatasetBundle(
        dataset="OhioT1DM",
        attack=attack,
        patient_ids=np.asarray(patient_ids, dtype=str),
        strata=np.asarray(strata, dtype=str),
        risk_benign=np.concatenate(risk_benign),
        risk_adversarial=np.concatenate(risk_adversarial),
        detector_benign=np.concatenate(detector_benign),
        detector_adversarial=np.concatenate(detector_adversarial),
        targets=np.concatenate(targets),
        victim_benign_loss=np.concatenate(benign_losses),
        victim_adversarial_loss=np.concatenate(adversarial_losses),
        timing_patient_ids=np.asarray(timing_ids, dtype=str),
        attack_seconds=np.asarray(attack_seconds, dtype=np.float64),
        risk_feature_indices=np.arange(7),
        risk_feature_names=OHIO_FEATURES,
        detector_feature_names=("glucose", "dose", "finger", "carbs"),
    )
    destination = artifact_path(repo_root, output_dir, "OhioT1DM", attack)
    bundle.save(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export empirical patient-labelled attack bundles")
    parser.add_argument("--dataset", choices=("OhioT1DM", "MIMIC", "PhysioNetCinC"), required=True)
    parser.add_argument("--attack", choices=ATTACKS, required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-dir", default="results/tdsc_revision")
    parser.add_argument(
        "--physionet-source-root",
        help="optional scoped root containing training_setA and training_setB",
    )
    parser.add_argument(
        "--mimic-raw-root",
        help="optional scoped MIMIC raw-output root containing one directory per attack",
    )
    parser.add_argument(
        "--physionet-raw-root",
        help="optional scoped raw-output root containing ATTACK/training_setA|B",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir)
    destination = artifact_path(repo_root, output_dir, args.dataset, args.attack)
    if args.resume and destination.exists():
        DatasetBundle.load(destination)
        print(f"Validated cached artifact: {destination}")
        return
    if args.dataset == "PhysioNetCinC":
        written = export_physionet(
            repo_root,
            output_dir,
            args.attack,
            source_root=Path(args.physionet_source_root).resolve()
            if args.physionet_source_root
            else None,
            raw_root=Path(args.physionet_raw_root).resolve()
            if args.physionet_raw_root
            else None,
        )
    elif args.dataset == "MIMIC":
        written = export_mimic(
            repo_root,
            output_dir,
            args.attack,
            raw_root=Path(args.mimic_raw_root).resolve() if args.mimic_raw_root else None,
        )
    else:
        written = export_ohio(repo_root, output_dir, args.attack)
    print(f"Wrote empirical artifact: {written}")


if __name__ == "__main__":
    main()
