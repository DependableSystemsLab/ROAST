"""Statistical and risk-scoring primitives for the revision experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import yaml
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class AttackBound:
    """A configured attack interval for one unflattened input feature."""

    feature_index: int
    lower: float
    upper: float

    def __post_init__(self):
        if not np.isfinite(self.lower) or not np.isfinite(self.upper):
            raise ValueError("attack bounds must be finite")
        if self.lower >= self.upper:
            raise ValueError("attack lower bound must be smaller than upper bound")


def parse_uret_bounds(path: Path | str, feature_stride: int) -> tuple[AttackBound, ...]:
    """Parse active numeric URET transformations and collapse flattened indices.

    Commented YAML entries are naturally ignored by ``safe_load``.  A feature
    occurring at several timestamps is returned once after reducing its flattened
    index modulo ``feature_stride``.
    """

    if feature_stride <= 0:
        raise ValueError("feature_stride must be positive")
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    transformations = config.get("transformer_params", []) or []
    found: dict[int, tuple[float, float]] = {}
    for transformation in transformations:
        if transformation.get("data_type") != "number":
            continue
        bounds = (
            transformation.get("init_args", {})
            .get("input_constraints", {})
            .get("bounds")
        )
        if not bounds:
            continue
        lower, upper = float(bounds["lower"]), float(bounds["upper"])
        indices = transformation.get("feature_index", [])
        if isinstance(indices, int):
            indices = [indices]
        for flattened_index in indices:
            index = int(flattened_index) % feature_stride
            previous = found.get(index)
            interval = (lower, upper)
            if previous is not None and previous != interval:
                raise ValueError(
                    f"feature {index} has conflicting URET bounds: {previous} and {interval}"
                )
            found[index] = interval
    if not found:
        raise ValueError(f"no active bounded numeric transformations found in {path}")
    return tuple(AttackBound(index, *found[index]) for index in sorted(found))


def fit_empirical_weights(
    benign: np.ndarray,
    targets: np.ndarray,
    *,
    task: str,
    seed: int = 20260819,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardized absolute coefficients and return weights and scales."""

    x = np.asarray(benign, dtype=np.float64)
    y = np.asarray(targets).reshape(-1)
    if x.ndim != 2 or len(x) != len(y) or x.shape[1] == 0:
        raise ValueError("benign must be a non-empty 2-D array aligned with targets")
    scaler = StandardScaler().fit(x)
    scales = np.asarray(scaler.scale_, dtype=np.float64)
    scales[~np.isfinite(scales) | (scales <= np.finfo(float).eps)] = 1.0
    transformed = scaler.transform(x)
    if task == "classification":
        if np.unique(y).size < 2:
            coefficients = np.ones(x.shape[1], dtype=np.float64)
        else:
            model = LogisticRegression(max_iter=2000, random_state=seed)
            model.fit(transformed, y)
            coefficients = np.abs(np.asarray(model.coef_, dtype=np.float64)).mean(axis=0)
    elif task == "regression":
        model = LinearRegression().fit(transformed, y)
        coefficients = np.abs(np.asarray(model.coef_, dtype=np.float64)).reshape(-1)
    else:
        raise ValueError("task must be 'classification' or 'regression'")
    total = float(np.sum(coefficients))
    if not np.isfinite(total) or total <= np.finfo(float).eps:
        weights = np.full(x.shape[1], 1.0 / x.shape[1], dtype=np.float64)
    else:
        weights = coefficients / total
    return weights, scales


def _distance_to_nearest_bound(values: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Absolute distance to the nearer endpoint of a configured attack band."""

    return np.minimum(np.abs(values - lower), np.abs(values - upper))


def compute_patient_risk(
    benign: np.ndarray,
    adversarial: np.ndarray,
    patient_ids: Sequence,
    weights: np.ndarray,
    scales: np.ndarray,
    *,
    bounds: Sequence[AttackBound] | None = None,
) -> dict[str, dict[str, np.ndarray | float]]:
    """Compute temporal impact profiles and optional band-distance profiles.

    Inputs contain only the features represented by ``weights``.  When bounds are
    supplied their feature indices must therefore address columns in these arrays.
    """

    x = np.asarray(benign, dtype=np.float64)
    x_adv = np.asarray(adversarial, dtype=np.float64)
    ids = np.asarray(patient_ids).astype(str)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    scales = np.asarray(scales, dtype=np.float64).reshape(-1)
    if x.shape != x_adv.shape or x.ndim != 2:
        raise ValueError("benign and adversarial must be aligned 2-D arrays")
    if len(ids) != len(x) or x.shape[1] != len(weights) or len(weights) != len(scales):
        raise ValueError("patient IDs, weights, and scales must align with the data")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must be nonnegative and sum to one")
    safe_scales = np.where(scales > np.finfo(float).eps, scales, 1.0)
    impact_rows = np.sum(weights * np.square((x_adv - x) / safe_scales), axis=1)

    distance_rows = None
    if bounds is not None:
        lower = np.full(x.shape[1], -np.inf, dtype=np.float64)
        upper = np.full(x.shape[1], np.inf, dtype=np.float64)
        bounded = np.zeros(x.shape[1], dtype=bool)
        for bound in bounds:
            if bound.feature_index < 0 or bound.feature_index >= x.shape[1]:
                raise IndexError(f"bound feature index {bound.feature_index} is out of range")
            lower[bound.feature_index] = bound.lower
            upper[bound.feature_index] = bound.upper
            bounded[bound.feature_index] = True
        if not bounded.any():
            raise ValueError("at least one bound must address an input feature")
        distances = np.zeros_like(x)
        distances[:, bounded] = _distance_to_nearest_bound(
            x[:, bounded], lower[bounded], upper[bounded]
        )
        distance_rows = np.sum(
            weights * np.square(distances / safe_scales), axis=1
        )

    result: dict[str, dict[str, np.ndarray | float]] = {}
    for patient_id in dict.fromkeys(ids.tolist()):
        mask = ids == patient_id
        impact_profile = impact_rows[mask]
        record: dict[str, np.ndarray | float] = {
            "impact_profile": impact_profile,
            "impact": float(np.mean(impact_profile)),
        }
        if distance_rows is not None:
            distance_profile = distance_rows[mask]
            record["distance_profile"] = distance_profile
            record["distance"] = float(np.mean(distance_profile))
        result[patient_id] = record
    return result


def partial_spearman(impact: Sequence[float], outcome: Sequence[float], control: Sequence[float]):
    """Partial Spearman correlation obtained by residualizing rank variables."""

    impact_rank = rankdata(np.asarray(impact, dtype=np.float64))
    outcome_rank = rankdata(np.asarray(outcome, dtype=np.float64))
    control_rank = rankdata(np.asarray(control, dtype=np.float64)).reshape(-1, 1)
    if len(impact_rank) < 4 or len(impact_rank) != len(outcome_rank) or len(impact_rank) != len(control_rank):
        raise ValueError("partial Spearman requires at least four aligned observations")
    impact_residual = impact_rank - LinearRegression().fit(control_rank, impact_rank).predict(control_rank)
    outcome_residual = outcome_rank - LinearRegression().fit(control_rank, outcome_rank).predict(control_rank)
    if np.std(impact_residual) == 0 or np.std(outcome_residual) == 0:
        return float("nan")
    return float(np.corrcoef(impact_residual, outcome_residual)[0, 1])


def bootstrap_partial_spearman(
    impact: Sequence[float],
    outcome: Sequence[float],
    control: Sequence[float],
    *,
    iterations: int = 10_000,
    seed: int = 20260819,
) -> tuple[float, float, float]:
    impact = np.asarray(impact, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    estimate = partial_spearman(impact, outcome, control)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        indices = rng.integers(0, len(impact), len(impact))
        value = partial_spearman(impact[indices], outcome[indices], control[indices])
        if np.isfinite(value):
            values.append(value)
    if not values:
        return estimate, float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    return estimate, float(low), float(high)


def incremental_cv_r2(
    impact: Sequence[float],
    outcome: Sequence[float],
    control: Sequence[float],
    *,
    folds: int = 5,
    seed: int = 20260819,
) -> float:
    """Out-of-fold R2 gain from adding impact to a distance-only ridge model."""

    impact = rankdata(np.asarray(impact, dtype=np.float64))
    outcome = rankdata(np.asarray(outcome, dtype=np.float64))
    control = rankdata(np.asarray(control, dtype=np.float64))
    count = len(outcome)
    splitter = KFold(n_splits=min(folds, count), shuffle=True, random_state=seed)
    pred_distance = np.empty(count, dtype=np.float64)
    pred_augmented = np.empty(count, dtype=np.float64)
    for train, test in splitter.split(np.arange(count)):
        distance_x = control.reshape(-1, 1)
        augmented_x = np.column_stack([control, impact])
        pred_distance[test] = Ridge(alpha=1.0).fit(distance_x[train], outcome[train]).predict(distance_x[test])
        pred_augmented[test] = Ridge(alpha=1.0).fit(augmented_x[train], outcome[train]).predict(augmented_x[test])
    return float(r2_score(outcome, pred_augmented) - r2_score(outcome, pred_distance))


def prevalence_standardized_auprc(
    labels: Sequence[int], scores: Sequence[float], prevalence: float = 0.05
) -> float:
    """Average precision after reweighting classes to a target prevalence."""

    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(s) or len(y) == 0 or set(np.unique(y)) != {0, 1}:
        raise ValueError("labels and scores must contain aligned binary classes")
    if not 0 < prevalence < 1:
        raise ValueError("prevalence must be between zero and one")
    observed = float(np.mean(y))
    weights = np.where(y == 1, prevalence / observed, (1.0 - prevalence) / (1.0 - observed))
    return float(average_precision_score(y, s, sample_weight=weights))


def select_threshold_at_fpr(
    labels: Sequence[int], scores: Sequence[float], max_fpr: float = 0.05
) -> float:
    """Choose the lowest validation threshold whose empirical FPR is within budget."""

    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    negative = np.sort(s[y == 0])
    if negative.size == 0:
        raise ValueError("validation data must contain benign examples")
    if not 0 <= max_fpr < 1:
        raise ValueError("max_fpr must be in [0, 1)")
    allowed = int(np.floor(max_fpr * negative.size))
    if allowed == 0:
        return float(np.nextafter(negative[-1], np.inf))
    return float(np.nextafter(negative[-allowed], np.inf))


def recall_at_fpr(
    validation_labels: Sequence[int],
    validation_scores: Sequence[float],
    test_labels: Sequence[int],
    test_scores: Sequence[float],
    max_fpr: float = 0.05,
) -> float:
    threshold = select_threshold_at_fpr(validation_labels, validation_scores, max_fpr)
    y = np.asarray(test_labels, dtype=int).reshape(-1)
    predictions = np.asarray(test_scores, dtype=np.float64).reshape(-1) >= threshold
    positives = y == 1
    if not positives.any():
        raise ValueError("test data must contain adversarial examples")
    return float(np.mean(predictions[positives]))


def break_even_cycles(overhead: float, baseline_training: float, roast_training: float) -> float:
    """Return exact retraining cycles to amortize overhead, or infinity."""

    if min(overhead, baseline_training, roast_training) < 0:
        raise ValueError("timings cannot be negative")
    savings = baseline_training - roast_training
    if savings <= 0:
        return float("inf")
    return float(overhead / savings)


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=np.float64)
    if values.ndim != 1 or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be one-dimensional and in [0, 1]")
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def equal_weight_pooled_fisher(estimates: Mapping[str, tuple[float, float, float]]):
    finite = [np.clip(value[0], -0.999999, 0.999999) for value in estimates.values() if np.isfinite(value[0])]
    if not finite:
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(finite))))
