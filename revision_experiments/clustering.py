"""Leakage-free exact or reference-medoid DTW clustering for ROAST profiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roast_core.clustering import _dtw_distance, cluster_risk_profiles

try:
    from dtaidistance import dtw
except ImportError:  # pragma: no cover - the tested Python fallback remains exact
    dtw = None


@dataclass(frozen=True)
class RevisionClusterResult:
    less_vulnerable: frozenset[str]
    more_vulnerable: frozenset[str]
    mode: str
    reference_patients: frozenset[str]
    medoids: tuple[str, str] | None


def _distance(left, right):
    left = np.asarray(left, dtype=np.double).reshape(-1)
    right = np.asarray(right, dtype=np.double).reshape(-1)
    if dtw is not None:
        # Keep medoid assignment consistent with the exact, unpruned distance
        # matrix.  Pruning may otherwise report infinity for valid profiles of
        # different lengths.
        return float(dtw.distance_fast(left, right, use_pruning=False))
    return _dtw_distance(left, right)


def _medoid(result, members):
    indices = np.asarray([result.labels.index(patient) for patient in members], dtype=int)
    within = result.distance_matrix[np.ix_(indices, indices)]
    totals = within.sum(axis=1)
    best = min(range(len(indices)), key=lambda index: (totals[index], members[index]))
    return members[best]


def cluster_profiles(records, *, exact_limit: int, reference_size: int, seed: int):
    """Cluster exactly or assign a large cohort to two exact-reference medoids."""

    records = [
        (str(patient), np.asarray(profile, dtype=float).reshape(-1))
        for patient, profile in records
    ]
    if exact_limit < 2 or reference_size < 2:
        raise ValueError("clustering limits must be at least two")
    if len(records) <= exact_limit:
        result = cluster_risk_profiles(records)
        return RevisionClusterResult(
            less_vulnerable=frozenset(result.less_vulnerable),
            more_vulnerable=frozenset(result.more_vulnerable),
            mode="exact_complete_linkage_dtw",
            reference_patients=frozenset(result.labels),
            medoids=None,
        )

    reference_count = min(reference_size, exact_limit, len(records))
    rng = np.random.default_rng(seed)
    reference_indices = np.sort(rng.choice(len(records), reference_count, replace=False))
    reference_records = [records[index] for index in reference_indices]
    reference = cluster_risk_profiles(reference_records)
    less_reference = sorted(reference.less_vulnerable)
    more_reference = sorted(reference.more_vulnerable)
    less_medoid = _medoid(reference, less_reference)
    more_medoid = _medoid(reference, more_reference)
    profiles = dict(records)
    reference_patients = set(reference.labels)
    less = set(reference.less_vulnerable)
    more = set(reference.more_vulnerable)
    for patient, profile in records:
        if patient in reference_patients:
            continue
        distance_less = _distance(profile, profiles[less_medoid])
        distance_more = _distance(profile, profiles[more_medoid])
        if (distance_less, less_medoid) <= (distance_more, more_medoid):
            less.add(patient)
        else:
            more.add(patient)
    return RevisionClusterResult(
        less_vulnerable=frozenset(less),
        more_vulnerable=frozenset(more),
        mode="reference_medoid_dtw",
        reference_patients=frozenset(reference_patients),
        medoids=(less_medoid, more_medoid),
    )
