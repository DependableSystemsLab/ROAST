"""Patient-labelled artifact contract and deterministic split utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class DatasetBundle:
    dataset: str
    attack: str
    patient_ids: np.ndarray
    strata: np.ndarray
    risk_benign: np.ndarray
    risk_adversarial: np.ndarray
    detector_benign: np.ndarray
    detector_adversarial: np.ndarray
    targets: np.ndarray
    victim_benign_loss: np.ndarray
    victim_adversarial_loss: np.ndarray
    timing_patient_ids: np.ndarray
    attack_seconds: np.ndarray
    risk_feature_indices: np.ndarray
    risk_feature_names: tuple[str, ...]
    detector_feature_names: tuple[str, ...]

    def __post_init__(self):
        row_count = len(self.patient_ids)
        arrays = (
            self.strata,
            self.risk_benign,
            self.risk_adversarial,
            self.detector_benign,
            self.detector_adversarial,
            self.targets,
            self.victim_benign_loss,
            self.victim_adversarial_loss,
        )
        if any(len(array) != row_count for array in arrays):
            raise ValueError("all bundle arrays must have the same row count")
        if self.risk_benign.shape != self.risk_adversarial.shape:
            raise ValueError("risk benign/adversarial arrays must align")
        if self.detector_benign.shape != self.detector_adversarial.shape:
            raise ValueError("detector benign/adversarial arrays must align")
        if self.risk_benign.ndim != 2 or self.detector_benign.ndim != 2:
            raise ValueError("feature arrays must be two-dimensional")
        if self.risk_benign.shape[1] != len(self.risk_feature_names):
            raise ValueError("risk feature names do not match risk columns")
        if self.risk_benign.shape[1] != len(self.risk_feature_indices):
            raise ValueError("risk feature indices do not match risk columns")
        if len(np.unique(self.risk_feature_indices)) != len(self.risk_feature_indices):
            raise ValueError("risk feature indices must be unique")
        if self.detector_benign.shape[1] != len(self.detector_feature_names):
            raise ValueError("detector feature names do not match detector columns")
        if len(self.timing_patient_ids) != len(self.attack_seconds):
            raise ValueError("patient timing identifiers and attack timings must align")
        timing_ids = self.timing_patient_ids.astype(str)
        # Only URET contributes to the lifecycle-overhead experiment. Requiring
        # timings for the three held-out attacks would force irrelevant extra
        # instrumentation and substantially inflate the raw-data run. Their
        # bundles therefore carry empty timing arrays; URET remains strict.
        if self.attack == "URET" and set(timing_ids) != set(self.patients):
            raise ValueError("URET attack timing must be present for every patient exactly once")
        if self.attack != "URET" and len(timing_ids) not in (0, len(self.patients)):
            raise ValueError("non-URET attack timing must be empty or complete")
        if len(np.unique(timing_ids)) != len(timing_ids):
            raise ValueError("attack timing patient identifiers must be unique")
        timings = np.asarray(self.attack_seconds, dtype=float)
        if not np.isfinite(timings).all() or np.any(timings < 0):
            raise ValueError("attack timings must be finite and nonnegative")
        if np.any(np.asarray(self.risk_feature_indices) < 0):
            raise ValueError("risk feature indices cannot be negative")
        if row_count == 0 or len(np.unique(self.patient_ids.astype(str))) < 2:
            raise ValueError("a bundle must contain at least two patients")

    @property
    def patients(self):
        return np.asarray(list(dict.fromkeys(self.patient_ids.astype(str).tolist())))

    def rows_for(self, patients: Iterable[str]):
        return np.isin(self.patient_ids.astype(str), np.asarray(list(patients)).astype(str))

    def save(self, path: Path | str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dataset=np.asarray(self.dataset),
            attack=np.asarray(self.attack),
            patient_ids=self.patient_ids.astype(str),
            strata=self.strata.astype(str),
            risk_benign=self.risk_benign,
            risk_adversarial=self.risk_adversarial,
            detector_benign=self.detector_benign,
            detector_adversarial=self.detector_adversarial,
            targets=self.targets,
            victim_benign_loss=self.victim_benign_loss,
            victim_adversarial_loss=self.victim_adversarial_loss,
            timing_patient_ids=self.timing_patient_ids.astype(str),
            attack_seconds=np.asarray(self.attack_seconds, dtype=np.float64),
            risk_feature_indices=np.asarray(self.risk_feature_indices, dtype=np.int64),
            risk_feature_names=np.asarray(self.risk_feature_names),
            detector_feature_names=np.asarray(self.detector_feature_names),
        )

    @classmethod
    def load(cls, path: Path | str):
        with np.load(path, allow_pickle=False) as data:
            return cls(
                dataset=str(data["dataset"]),
                attack=str(data["attack"]),
                patient_ids=data["patient_ids"].astype(str),
                strata=data["strata"].astype(str),
                risk_benign=np.asarray(data["risk_benign"], dtype=np.float64),
                risk_adversarial=np.asarray(data["risk_adversarial"], dtype=np.float64),
                detector_benign=np.asarray(data["detector_benign"], dtype=np.float64),
                detector_adversarial=np.asarray(data["detector_adversarial"], dtype=np.float64),
                targets=np.asarray(data["targets"]),
                victim_benign_loss=np.asarray(data["victim_benign_loss"], dtype=np.float64),
                victim_adversarial_loss=np.asarray(data["victim_adversarial_loss"], dtype=np.float64),
                timing_patient_ids=data["timing_patient_ids"].astype(str),
                attack_seconds=np.asarray(data["attack_seconds"], dtype=np.float64),
                risk_feature_indices=np.asarray(data["risk_feature_indices"], dtype=np.int64),
                risk_feature_names=tuple(data["risk_feature_names"].astype(str)),
                detector_feature_names=tuple(data["detector_feature_names"].astype(str)),
            )


def artifact_path(root: Path, output_dir: Path, dataset: str, attack: str):
    base = output_dir if output_dir.is_absolute() else root / output_dir
    return base / "artifacts" / dataset / f"{attack}.npz"


def load_artifact_matrix(root: Path, output_dir: Path, datasets, attacks):
    bundles = {}
    missing = []
    for dataset in datasets:
        for attack in attacks:
            path = artifact_path(root, output_dir, dataset, attack)
            if path.exists():
                bundles[(dataset, attack)] = DatasetBundle.load(path)
            else:
                missing.append(path)
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "patient-labelled revision artifacts are missing:\n"
            f"{formatted}\nExport every attack with DatasetBundle.save() as documented in "
            "revision_experiments/README.md, or use --synthetic for a smoke run. "
            "Legacy row-level defense arrays are intentionally rejected."
        )
    validate_artifact_matrix(bundles, datasets, attacks)
    return bundles


def validate_artifact_matrix(bundles, datasets, attacks):
    """Reject misaligned attack exports before any fold or model is constructed."""

    for dataset in datasets:
        reference = bundles[(dataset, "URET")]
        for attack in attacks:
            bundle = bundles[(dataset, attack)]
            if bundle.dataset != dataset or bundle.attack != attack:
                raise ValueError(f"artifact metadata mismatch for {dataset}/{attack}")
            if not np.array_equal(reference.patient_ids.astype(str), bundle.patient_ids.astype(str)):
                raise ValueError(f"patient row order differs across {dataset} attack artifacts")
            if not np.array_equal(reference.strata.astype(str), bundle.strata.astype(str)):
                raise ValueError(f"strata differ across {dataset} attack artifacts")
            if not np.array_equal(reference.targets, bundle.targets):
                raise ValueError(f"targets differ across {dataset} attack artifacts")
            if not np.allclose(
                reference.victim_benign_loss,
                bundle.victim_benign_loss,
                rtol=1e-10,
                atol=1e-12,
            ):
                raise ValueError(f"benign victim losses differ across {dataset} attack artifacts")
            if reference.detector_feature_names != bundle.detector_feature_names:
                raise ValueError(f"detector features differ across {dataset} attack artifacts")
            if not np.allclose(
                reference.detector_benign,
                bundle.detector_benign,
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
            ):
                raise ValueError(f"benign detector inputs differ across {dataset} attack artifacts")
            numeric = (
                bundle.risk_benign,
                bundle.risk_adversarial,
                bundle.detector_benign,
                bundle.detector_adversarial,
                bundle.victim_benign_loss,
                bundle.victim_adversarial_loss,
            )
            if not all(np.isfinite(value).all() for value in numeric):
                raise ValueError(f"non-finite values in {dataset}/{attack} artifact")


def patient_strata(bundle: DatasetBundle):
    ids = bundle.patient_ids.astype(str)
    result = {}
    for patient in bundle.patients:
        values = bundle.strata[ids == patient].astype(str)
        labels, counts = np.unique(values, return_counts=True)
        result[patient] = labels[np.argmax(counts)]
    return result


def make_patient_folds(bundle: DatasetBundle, folds: int, seed: int):
    patients = bundle.patients
    strata_map = patient_strata(bundle)
    strata = np.asarray([strata_map[patient] for patient in patients])
    unique, counts = np.unique(strata, return_counts=True)
    n_splits = min(folds, len(patients), int(np.min(counts)))
    if n_splits < 2:
        # Preserve patient disjointness even when a tiny cohort cannot be stratified.
        ordered = np.arange(len(patients))
        rng = np.random.default_rng(seed)
        rng.shuffle(ordered)
        chunks = np.array_split(ordered, min(folds, len(patients)))
        splits = []
        for test in chunks:
            train = np.setdiff1d(ordered, test, assume_unique=False)
            splits.append((patients[train], patients[test]))
        return splits
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(patients[train], patients[test]) for train, test in splitter.split(patients, strata)]


def assert_patient_disjoint(train_patients, test_patients):
    overlap = set(map(str, train_patients)) & set(map(str, test_patients))
    if overlap:
        raise AssertionError(f"patient leakage detected: {sorted(overlap)[:5]}")


def make_inner_split(train_patients, strata_map, seed: int, validation_fraction=0.2):
    patients = np.asarray(train_patients).astype(str)
    if len(patients) < 3:
        raise ValueError("inner validation requires at least three training patients")
    strata = np.asarray([strata_map[patient] for patient in patients])
    rng = np.random.default_rng(seed)
    validation = []
    for label in np.unique(strata):
        candidates = patients[strata == label].copy()
        rng.shuffle(candidates)
        take = max(1, int(round(len(candidates) * validation_fraction)))
        if take == len(candidates) and len(candidates) > 1:
            take -= 1
        validation.extend(candidates[:take])
    validation = np.asarray(validation).astype(str)
    training = np.asarray([patient for patient in patients if patient not in set(validation)])
    if len(training) == 0:
        validation = validation[:-1]
        training = np.asarray([patient for patient in patients if patient not in set(validation)])
    assert_patient_disjoint(training, validation)
    return training, validation


def make_synthetic_bundles(datasets, attacks, *, seed=20260819, patients=30, rows=16, features=4):
    """Create deterministic, patient-labelled smoke data; never paper results."""

    bundles = {}
    dataset_offsets = {name: index * 0.15 for index, name in enumerate(datasets)}
    attack_strength = {name: 0.55 + index * 0.08 for index, name in enumerate(attacks)}
    for dataset_index, dataset in enumerate(datasets):
        base_rng = np.random.default_rng(seed + dataset_index * 100)
        patient_ids = np.repeat([f"{dataset[:3]}-{index:03d}" for index in range(patients)], rows)
        patient_risk = np.repeat(np.linspace(0.15, 1.0, patients), rows)
        patient_shift = np.repeat(base_rng.normal(0, 0.35, size=(patients, features)), rows, axis=0)
        benign = base_rng.normal(0, 0.45, size=(patients * rows, features)) + patient_shift
        target = (benign[:, 0] + benign[:, 1] > dataset_offsets[dataset]).astype(int)
        base_loss = np.square(benign[:, 0] - target)
        strata = np.where(np.repeat(np.arange(patients), rows) % 2, "1", "0")
        names = tuple(f"feature_{index}" for index in range(features))
        timing_patient_ids = np.asarray(list(dict.fromkeys(patient_ids.tolist())))
        for attack_index, attack in enumerate(attacks):
            rng = np.random.default_rng(seed + dataset_index * 100 + attack_index + 1)
            direction = np.zeros(features)
            direction[0] = 1.0
            direction[1] = 0.4
            delta = attack_strength[attack] * patient_risk[:, None] * direction
            delta += rng.normal(0, 0.04, size=benign.shape)
            adversarial = benign + delta
            adversarial_loss = base_loss + np.maximum(delta[:, 0], 0) * patient_risk
            attack_seconds = rng.lognormal(mean=-4.1, sigma=0.15, size=patients)
            bundles[(dataset, attack)] = DatasetBundle(
                dataset=dataset,
                attack=attack,
                patient_ids=patient_ids,
                strata=strata,
                risk_benign=benign,
                risk_adversarial=adversarial,
                detector_benign=benign,
                detector_adversarial=adversarial,
                targets=target,
                victim_benign_loss=base_loss,
                victim_adversarial_loss=adversarial_loss,
                timing_patient_ids=timing_patient_ids,
                attack_seconds=attack_seconds,
                risk_feature_indices=np.arange(features, dtype=np.int64),
                risk_feature_names=names,
                detector_feature_names=names,
            )
    validate_artifact_matrix(bundles, datasets, attacks)
    return bundles
