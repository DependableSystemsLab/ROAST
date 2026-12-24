"""Prepare deterministic, real-patient artifacts for the scoped R1/R2 run."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DatasetBundle, artifact_path, patient_strata


ATTACKS = ("URET", "FGSM", "PGD", "CW")


def _stratified_sample(records, count, seed):
    """Sample an exact-size cohort proportionally within every observed stratum."""

    if count >= len(records):
        return list(records)
    rng = np.random.default_rng(seed)
    groups = {}
    for record in records:
        groups.setdefault(str(record[1]), []).append(record)
    allocation = {label: int(np.floor(count * len(group) / len(records))) for label, group in groups.items()}
    if count >= len(groups):
        for label in groups:
            allocation[label] = max(1, allocation[label])
    while sum(allocation.values()) > count:
        label = max(allocation, key=lambda value: allocation[value])
        allocation[label] -= 1
    remainders = sorted(
        groups,
        key=lambda label: (count * len(groups[label]) / len(records) - allocation[label], label),
        reverse=True,
    )
    cursor = 0
    while sum(allocation.values()) < count:
        label = remainders[cursor % len(remainders)]
        if allocation[label] < len(groups[label]):
            allocation[label] += 1
        cursor += 1
    selected = []
    for label in sorted(groups):
        group = list(groups[label])
        order = rng.permutation(len(group))[: allocation[label]]
        selected.extend(group[index] for index in order)
    return sorted(selected, key=lambda record: str(record[0]))


def _physionet_stratum(path: Path):
    with open(path, encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="|")
        header = next(reader)
        label_index = header.index("SepsisLabel")
        ever_septic = any(int(float(row[label_index])) == 1 for row in reader if row)
    return str(int(ever_septic))


def _write_physionet_cohorts(repo_root: Path, scoped_root: Path, per_cohort: int, seed: int):
    cohort_root = scoped_root / "cohorts" / "PhysioNetCinC"
    manifest_path = scoped_root / "cohorts" / "physionet_patients.csv"
    if manifest_path.exists():
        existing = pd.read_csv(manifest_path, dtype=str)
        counts = existing.groupby("cohort").size().to_dict()
        if counts == {"A": per_cohort, "B": per_cohort} and all(
            (cohort_root / f"training_set{cohort}" / Path(source).name).exists()
            for cohort, source in zip(existing.cohort, existing.source)
        ):
            return cohort_root, existing
    rows = []
    for offset, source_name in enumerate(("training_setA", "training_setB")):
        cohort = source_name[-1]
        source = repo_root / "PhysioNetCinC" / "input" / source_name
        destination = cohort_root / source_name
        destination.mkdir(parents=True, exist_ok=True)
        records = [(path, _physionet_stratum(path)) for path in sorted(source.glob("*.psv"))]
        selected = _stratified_sample(records, per_cohort, seed + offset)
        expected_names = {path.name for path, _ in selected}
        existing_names = {path.name for path in destination.glob("*.psv")}
        unexpected = existing_names - expected_names
        if unexpected:
            raise ValueError(f"scoped cohort contains unexpected files: {sorted(unexpected)[:5]}")
        for source_path, stratum in selected:
            link = destination / source_path.name
            if not link.exists():
                link.symlink_to(source_path.resolve())
            rows.append(
                {
                    "dataset": "PhysioNetCinC",
                    "cohort": cohort,
                    "patient_id": f"{cohort}:{source_path.stem}",
                    "stratum": stratum,
                    "source": str(source_path.resolve()),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["cohort", "patient_id"])
    frame.to_csv(manifest_path, index=False)
    return cohort_root, frame


def _subset_bundle(bundle: DatasetBundle, selected_patients):
    selected = np.asarray(sorted(map(str, selected_patients)))
    rows = np.isin(bundle.patient_ids.astype(str), selected)
    timing_rows = np.isin(bundle.timing_patient_ids.astype(str), selected)
    return DatasetBundle(
        dataset=bundle.dataset,
        attack=bundle.attack,
        patient_ids=bundle.patient_ids[rows],
        strata=bundle.strata[rows],
        risk_benign=bundle.risk_benign[rows],
        risk_adversarial=bundle.risk_adversarial[rows],
        detector_benign=bundle.detector_benign[rows],
        detector_adversarial=bundle.detector_adversarial[rows],
        targets=bundle.targets[rows],
        victim_benign_loss=bundle.victim_benign_loss[rows],
        victim_adversarial_loss=bundle.victim_adversarial_loss[rows],
        timing_patient_ids=bundle.timing_patient_ids[timing_rows],
        attack_seconds=bundle.attack_seconds[timing_rows],
        risk_feature_indices=bundle.risk_feature_indices,
        risk_feature_names=bundle.risk_feature_names,
        detector_feature_names=bundle.detector_feature_names,
    )


def _prepare_existing_artifacts(repo_root: Path, scoped_root: Path, mimic_count: int, seed: int):
    full_output = repo_root / "results" / "tdsc_revision"
    scoped_output = scoped_root
    mimic_manifest = scoped_root / "cohorts" / "mimic_patients.csv"
    if mimic_manifest.exists():
        existing = pd.read_csv(mimic_manifest, dtype=str)
        if len(existing) != mimic_count or set(existing.columns) != {"dataset", "patient_id", "stratum"}:
            raise ValueError("existing scoped MIMIC manifest does not match configured cohort")
    else:
        mimic_reference = DatasetBundle.load(artifact_path(repo_root, full_output, "MIMIC", "URET"))
        strata = patient_strata(mimic_reference)
        records = [(patient, strata[patient]) for patient in mimic_reference.patients]
        selected_records = _stratified_sample(records, mimic_count, seed)
        pd.DataFrame(
            [
                {"dataset": "MIMIC", "patient_id": patient, "stratum": stratum}
                for patient, stratum in selected_records
            ]
        ).to_csv(mimic_manifest, index=False)

    for attack in ATTACKS:
        source = artifact_path(repo_root, full_output, "OhioT1DM", attack)
        destination = artifact_path(repo_root, scoped_output, "OhioT1DM", attack)
        if destination.exists():
            DatasetBundle.load(destination)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def prepare(repo_root: Path, scoped_root: Path, *, mimic_patients: int, physionet_per_cohort: int, seed: int):
    scoped_root.mkdir(parents=True, exist_ok=True)
    (scoped_root / "cohorts").mkdir(parents=True, exist_ok=True)
    cohort_root, physionet = _write_physionet_cohorts(
        repo_root, scoped_root, physionet_per_cohort, seed + 100
    )
    _prepare_existing_artifacts(repo_root, scoped_root, mimic_patients, seed + 200)
    summary = pd.DataFrame(
        [
            {"dataset": "OhioT1DM", "patients": 12},
            {"dataset": "MIMIC", "patients": mimic_patients},
            {"dataset": "PhysioNetCinC", "patients": len(physionet)},
        ]
    )
    summary.to_csv(scoped_root / "cohorts" / "cohort_summary.csv", index=False)
    print(f"Prepared scoped cohorts under {cohort_root}")
    print(summary.to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare scoped empirical R1/R2 cohorts")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-dir", default="results/tdsc_revision_scoped")
    parser.add_argument("--mimic-patients", type=int, required=True)
    parser.add_argument("--physionet-patients-per-cohort", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    scoped_root = Path(args.output_dir)
    if not scoped_root.is_absolute():
        scoped_root = repo_root / scoped_root
    prepare(
        repo_root,
        scoped_root,
        mimic_patients=args.mimic_patients,
        physionet_per_cohort=args.physionet_patients_per_cohort,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
