"""Resumable implementations of the three prespecified ROAST experiments."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from .clustering import cluster_profiles
from .config import resolve_path
from .core import (
    AttackBound,
    benjamini_hochberg,
    bootstrap_partial_spearman,
    break_even_cycles,
    compute_patient_risk,
    equal_weight_pooled_fisher,
    fit_empirical_weights,
    incremental_cv_r2,
    parse_uret_bounds,
    partial_spearman,
    prevalence_standardized_auprc,
    recall_at_fpr,
)
from .data import (
    DatasetBundle,
    assert_patient_disjoint,
    make_inner_split,
    make_patient_folds,
    patient_strata,
)
from .detectors import (
    DetectorAdapter,
    make_detector,
    patient_windows,
    synchronize_accelerator,
)
from .figures import plot_break_even, plot_discrimination, plot_risk_validity


FIGURE_NAMES = {
    "risk-validity": "risk_score_incremental_validity.pdf",
    "discrimination": "prevalence_standardized_auprc.pdf",
    "break-even": "amortized_break_even.pdf",
}


def _results_dir(config):
    path = resolve_path(config, "output_dir")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _figure_path(config, experiment):
    path = resolve_path(config, "figure_dir") / FIGURE_NAMES[experiment]
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _uret_bounds(config, bundle: DatasetBundle, synthetic: bool):
    if synthetic:
        count = min(2, bundle.risk_benign.shape[1])
        return np.arange(count), tuple(AttackBound(index, 0.4, 1.0) for index in range(count))
    settings = config["uret"][bundle.dataset]
    source = Path(config["repo_root"]) / settings["config"]
    parsed = parse_uret_bounds(source, int(settings["feature_stride"]))
    source_to_column = {
        int(source_index): column
        for column, source_index in enumerate(bundle.risk_feature_indices)
    }
    selected = [bound for bound in parsed if bound.feature_index in source_to_column]
    if len(selected) != len(parsed):
        missing = sorted(set(bound.feature_index for bound in parsed) - set(source_to_column))
        raise ValueError(
            f"{bundle.dataset} artifact omits configured URET features {missing}; "
            "risk_feature_indices must identify every active feature"
        )
    columns = np.asarray([source_to_column[bound.feature_index] for bound in selected], dtype=int)
    remapped = tuple(
        AttackBound(position, bound.lower, bound.upper)
        for position, bound in enumerate(selected)
    )
    return columns, remapped


def _fit_risk(bundle, row_mask, columns, config):
    return fit_empirical_weights(
        bundle.risk_benign[row_mask][:, columns],
        bundle.targets[row_mask],
        task=config["dataset_tasks"][bundle.dataset],
        seed=int(config["seed"]),
    )


def _profiles(bundle, row_mask, columns, weights, scales, bounds):
    return compute_patient_risk(
        bundle.risk_benign[row_mask][:, columns],
        bundle.risk_adversarial[row_mask][:, columns],
        bundle.patient_ids[row_mask],
        weights,
        scales,
        bounds=bounds,
    )


def _cluster_less_vulnerable(profiles, config, seed):
    records = [(patient, record["impact_profile"]) for patient, record in profiles.items()]
    settings = config["clustering"]
    return cluster_profiles(
        records,
        exact_limit=int(settings["exact_limit"]),
        reference_size=int(settings["reference_size"]),
        seed=seed,
    )


def _normalized_patient_loss_increase(bundle: DatasetBundle, patients):
    values = {}
    ids = bundle.patient_ids.astype(str)
    for patient in patients:
        mask = ids == str(patient)
        benign = float(np.mean(bundle.victim_benign_loss[mask]))
        adversarial = float(np.mean(bundle.victim_adversarial_loss[mask]))
        values[str(patient)] = (adversarial - benign) / max(abs(benign), 1e-8)
    return values


def _bootstrap_pooled_risk(patient_records, iterations, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(iterations):
        estimates = {}
        for dataset, group in patient_records.groupby("dataset"):
            sampled = group.iloc[rng.integers(0, len(group), len(group))]
            try:
                estimate = partial_spearman(sampled.impact, sampled.vulnerability, sampled.distance)
            except ValueError:
                estimate = float("nan")
            estimates[dataset] = (estimate, float("nan"), float("nan"))
        pooled = equal_weight_pooled_fisher(estimates)
        if np.isfinite(pooled):
            samples.append(pooled)
    if not samples:
        return float("nan"), float("nan")
    return tuple(map(float, np.quantile(samples, [0.025, 0.975])))


def run_risk_validity(config, bundles, *, resume=False, synthetic=False):
    """Cross-fit impact/distance and relate it to three held-out white-box attacks."""

    result_dir = _results_dir(config) / "risk_validity"
    result_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path = result_dir / "aggregate.csv"
    if resume and aggregate_path.exists() and (result_dir / "patients.csv").exists():
        aggregate_frame = pd.read_csv(aggregate_path)
        plot_risk_validity(
            aggregate_frame,
            _figure_path(config, "risk-validity"),
            synthetic=synthetic,
            note=config.get("figure_note"),
        )
        return aggregate_frame
    patient_rows = []
    stage_rows = []
    weight_rows = []
    estimates = {}
    for dataset_index, dataset in enumerate(config["datasets"]):
        bundle = bundles[(dataset, "URET")]
        columns, bounds = _uret_bounds(config, bundle, synthetic)
        folds = make_patient_folds(bundle, int(config["outer_folds"]), int(config["fold_seeds"][0]))
        crossfit = {}
        for fold, (train_patients, test_patients) in enumerate(folds):
            assert_patient_disjoint(train_patients, test_patients)
            train_rows = bundle.rows_for(train_patients)
            test_rows = bundle.rows_for(test_patients)
            start = time.perf_counter()
            weights, scales = _fit_risk(bundle, train_rows, columns, config)
            for position, (column, weight, scale) in enumerate(zip(columns, weights, scales)):
                weight_rows.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "risk_column": int(column),
                        "base_feature_index": int(bundle.risk_feature_indices[column]),
                        "feature_name": bundle.risk_feature_names[column],
                        "weight": float(weight),
                        "scale": float(scale),
                        "bound_lower": bounds[position].lower,
                        "bound_upper": bounds[position].upper,
                    }
                )
            profiles = _profiles(bundle, test_rows, columns, weights, scales, bounds)
            for record in profiles.values():
                record["fold"] = fold
            elapsed = time.perf_counter() - start
            stage_rows.append(
                {"dataset": dataset, "fold": fold, "stage": "risk_profile", "seconds": elapsed}
            )
            crossfit.update(profiles)

        heldout = {
            attack: _normalized_patient_loss_increase(bundles[(dataset, attack)], bundle.patients)
            for attack in ("FGSM", "PGD", "CW")
        }
        for patient in bundle.patients:
            vulnerability = float(np.mean([heldout[attack][patient] for attack in heldout]))
            patient_rows.append(
                {
                    "dataset": dataset,
                    "patient_id": patient,
                    "fold": crossfit[patient]["fold"],
                    "impact": crossfit[patient]["impact"],
                    "distance": crossfit[patient]["distance"],
                    "vulnerability": vulnerability,
                    "vulnerability_fgsm": heldout["FGSM"][patient],
                    "vulnerability_pgd": heldout["PGD"][patient],
                    "vulnerability_cw": heldout["CW"][patient],
                }
            )
        group = pd.DataFrame([row for row in patient_rows if row["dataset"] == dataset])
        estimate, low, high = bootstrap_partial_spearman(
            group.impact,
            group.vulnerability,
            group.distance,
            iterations=int(config["bootstrap_iterations"]),
            seed=int(config["seed"]) + dataset_index,
        )
        estimates[dataset] = (estimate, low, high)
        group.to_csv(result_dir / f"{dataset}_patients.csv", index=False)

    patient_frame = pd.DataFrame(patient_rows)
    patient_frame.to_csv(result_dir / "patients.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(result_dir / "stage_timings.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(result_dir / "risk_weights.csv", index=False)
    aggregate = []
    for dataset, (estimate, low, high) in estimates.items():
        group = patient_frame[patient_frame.dataset == dataset]
        aggregate.append(
            {
                "dataset": dataset,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "secondary": incremental_cv_r2(
                    group.impact,
                    group.vulnerability,
                    group.distance,
                    folds=int(config["outer_folds"]),
                    seed=int(config["seed"]),
                ),
                "n_patients": len(group),
            }
        )
    pooled = equal_weight_pooled_fisher(estimates)
    pooled_low, pooled_high = _bootstrap_pooled_risk(
        patient_frame, int(config["bootstrap_iterations"]), int(config["seed"]) + 991
    )
    aggregate.append(
        {
            "dataset": "Pooled",
            "estimate": pooled,
            "ci_low": pooled_low,
            "ci_high": pooled_high,
            "secondary": float(np.mean([row["secondary"] for row in aggregate])),
            "n_patients": len(patient_frame),
        }
    )
    aggregate_frame = pd.DataFrame(aggregate)
    aggregate_frame.to_csv(aggregate_path, index=False)
    aggregate_frame.assign(source_row=lambda value: np.arange(len(value))).to_csv(
        result_dir / "figure_trace.csv", index=False
    )
    plot_risk_validity(
        aggregate_frame,
        _figure_path(config, "risk-validity"),
        synthetic=synthetic,
        note=config.get("figure_note"),
    )
    return aggregate_frame


def _changed_rows(bundle, rows):
    changed = np.any(
        ~np.isclose(bundle.detector_benign[rows], bundle.detector_adversarial[rows], rtol=0, atol=1e-12),
        axis=1,
    )
    if not changed.any():
        raise ValueError(f"{bundle.dataset}/{bundle.attack} contains no changed adversarial examples")
    return changed


def _training_rows(bundle, patients, *, strategy, less_vulnerable, seed):
    rows = bundle.rows_for(patients)
    benign = bundle.detector_benign[rows]
    ids = bundle.patient_ids[rows].astype(str)
    if strategy == "all_benign":
        return benign, ids
    lv_rows = rows & np.isin(bundle.patient_ids.astype(str), np.asarray(sorted(less_vulnerable)))
    changed = _changed_rows(bundle, lv_rows)
    candidates = bundle.detector_adversarial[lv_rows][changed]
    candidate_ids = bundle.patient_ids[lv_rows].astype(str)[changed]
    if len(candidates) == 0:
        raise ValueError("ROAST training has no changed OE candidates")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(candidates), size=len(benign), replace=len(candidates) < len(benign))
    return (
        np.concatenate([benign, candidates[selected]], axis=0),
        np.concatenate([ids, np.char.add(candidate_ids[selected], "::oe")]),
    )


def _evaluation_rows(
    bundle,
    patients,
    *,
    sequence_length=None,
    left_pad=False,
    max_pairs=None,
    seed=0,
):
    rows = bundle.rows_for(patients)
    benign = bundle.detector_benign[rows]
    adversarial = bundle.detector_adversarial[rows]
    ids = bundle.patient_ids[rows].astype(str)
    changed = _changed_rows(bundle, rows)
    if sequence_length is None:
        changed_indices = np.flatnonzero(changed)
        selected = _patient_balanced_indices(ids[changed], max_pairs, seed)
        changed_indices = changed_indices[selected]
        values = np.concatenate([benign[changed_indices], adversarial[changed_indices]], axis=0)
        labels = np.concatenate(
            [np.zeros(len(changed_indices), dtype=int), np.ones(len(changed_indices), dtype=int)]
        )
        owners = np.concatenate([ids[changed_indices], ids[changed_indices]])
        return values, labels, owners
    benign_windows, owners = patient_windows(
        benign, ids, sequence_length, left_pad=left_pad
    )
    adversarial_windows, adversarial_owners = patient_windows(
        adversarial, ids, sequence_length, left_pad=left_pad
    )
    if len(benign_windows) != len(adversarial_windows) or not np.array_equal(owners, adversarial_owners):
        raise AssertionError("paired sequence construction lost alignment")
    changed_windows = np.any(~np.isclose(benign_windows, adversarial_windows, rtol=0, atol=1e-12), axis=(1, 2))
    if not changed_windows.any():
        raise ValueError("no changed adversarial windows remain after sequence construction")
    changed_indices = np.flatnonzero(changed_windows)
    selected = _patient_balanced_indices(owners[changed_windows], max_pairs, seed)
    changed_indices = changed_indices[selected]
    values = np.concatenate(
        [benign_windows[changed_indices], adversarial_windows[changed_indices]], axis=0
    )
    labels = np.concatenate(
        [np.zeros(len(changed_indices), dtype=int), np.ones(len(changed_indices), dtype=int)]
    )
    return values, labels, np.concatenate([owners[changed_indices], owners[changed_indices]])


def _patient_balanced_indices(owners, limit, seed):
    """Select at most ``limit`` examples without allowing long stays to dominate."""

    owners = np.asarray(owners).astype(str)
    if limit is None or len(owners) <= int(limit):
        return np.arange(len(owners), dtype=int)
    rng = np.random.default_rng(seed)
    patients = np.asarray(list(dict.fromkeys(owners.tolist())))
    rng.shuffle(patients)
    queues = {}
    for patient in patients:
        indices = np.flatnonzero(owners == patient)
        rng.shuffle(indices)
        queues[patient] = indices.tolist()
    selected = []
    while len(selected) < int(limit):
        added = False
        for patient in patients:
            if queues[patient]:
                selected.append(queues[patient].pop())
                added = True
                if len(selected) == int(limit):
                    break
        if not added:
            break
    return np.asarray(selected, dtype=int)


def _detector_training(values, ids, detector, config, *, strategy="all_benign", seed=0):
    length = config.get("sequence_lengths", {}).get(detector)
    if length is None:
        training = np.asarray(values)
        owners = np.asarray(ids).astype(str)
    else:
        training, owners = patient_windows(
            values, ids, int(length), left_pad=detector == "LSTMAE"
        )
    if len(training) == 0:
        raise ValueError(f"{detector} has no patient-contained training windows")
    limit = config.get("sampling", {}).get("max_training_examples_per_source")
    if limit is None:
        return training
    if strategy == "roast":
        is_oe = np.char.endswith(owners, "::oe")
        benign = _patient_balanced_indices(owners[~is_oe], limit, seed)
        oe = _patient_balanced_indices(owners[is_oe], limit, seed + 1)
        benign_rows = np.flatnonzero(~is_oe)[benign]
        oe_rows = np.flatnonzero(is_oe)[oe]
        return training[np.concatenate([benign_rows, oe_rows])]
    selected = _patient_balanced_indices(owners, limit, seed)
    return training[selected]


def _fit_cached_detector(cache_path, detector, training, config, seed, *, nu=None, resume=False):
    if resume and cache_path.exists():
        return DetectorAdapter.load(cache_path), 0.0, True
    parameters = config.get("detector_parameters", {}).get(detector, {})
    model = make_detector(detector, seed=seed, parameters=parameters, nu=nu)
    synchronize_accelerator()
    start = time.perf_counter()
    model.fit(training)
    synchronize_accelerator()
    elapsed = time.perf_counter() - start
    model.save(cache_path)
    return model, elapsed, False


def _model_cache_path(result_dir, dataset, fold, strategy, detector, nu=None):
    suffix = f"_nu-{nu:.2f}" if nu is not None else ""
    return result_dir / "cache" / dataset / f"fold-{fold}" / strategy / f"{detector}{suffix}.pkl"


def _raw_score_path(result_dir, dataset, attack, detector, strategy, fold):
    return result_dir / "raw_scores" / dataset / attack / detector / strategy / f"fold-{fold}.csv.gz"


def _hierarchical_summaries(paired, config):
    """Bootstrap detector/attack cells and folds, pooling datasets equally."""

    rng = np.random.default_rng(int(config["seed"]) + 447)
    iterations = int(config["bootstrap_iterations"])
    output = []
    for metric in ("delta_auprc", "delta_recall_at_fpr"):
        dataset_draws = {}
        for dataset in config["datasets"]:
            subset = paired[paired.dataset == dataset]
            cells = [
                group[metric].to_numpy(dtype=float)
                for _, group in subset.groupby(["detector", "attack"], sort=True)
            ]
            if len(cells) != len(config["detectors"]) * len(config["attacks"]):
                raise AssertionError(f"{dataset} is missing detector/attack cells for {metric}")
            draws = np.empty(iterations, dtype=float)
            for iteration in range(iterations):
                sampled_cells = rng.integers(0, len(cells), len(cells))
                draws[iteration] = np.mean(
                    [
                        np.mean(rng.choice(cells[index], len(cells[index]), replace=True))
                        for index in sampled_cells
                    ]
                )
            dataset_draws[dataset] = draws
            low, high = np.quantile(draws, [0.025, 0.975])
            output.append(
                {
                    "metric": metric,
                    "dataset": dataset,
                    "estimate": float(np.mean([np.mean(cell) for cell in cells])),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "bootstrap_unit": "detector/attack cell, then fold",
                }
            )
        pooled_draws = np.mean(np.vstack([dataset_draws[name] for name in config["datasets"]]), axis=0)
        low, high = np.quantile(pooled_draws, [0.025, 0.975])
        output.append(
            {
                "metric": metric,
                "dataset": "Pooled",
                "estimate": float(
                    np.mean(
                        [row["estimate"] for row in output if row["metric"] == metric and row["dataset"] != "Pooled"]
                    )
                ),
                "ci_low": float(low),
                "ci_high": float(high),
                "bootstrap_unit": "equal dataset weight",
            }
        )
    return pd.DataFrame(output)


def _select_ocsvm_nu(result_dir, dataset, attack, fold, strategy, training, validation, labels, config, seed, resume):
    best = None
    for nu in config["oneclass_nu_grid"]:
        cache = _model_cache_path(result_dir, dataset, fold, strategy, "OneClassSVM", float(nu))
        model, elapsed, cached = _fit_cached_detector(
            cache, "OneClassSVM", training, config, seed, nu=float(nu), resume=resume
        )
        score = prevalence_standardized_auprc(labels, model.score(validation), config["target_prevalence"])
        candidate = (score, -float(nu), float(nu), model, elapsed, cached)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return best[2], best[3], best[4], best[5]


def run_discrimination(config, bundles, *, resume=False, synthetic=False):
    """Run the fixed 3x4x5x2x5 patient-disjoint detector evaluation."""

    result_dir = _results_dir(config) / "discrimination"
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = result_dir / "metrics.csv"
    metrics = pd.read_csv(metrics_path).to_dict("records") if resume and metrics_path.exists() else []
    split_rows = []
    cluster_rows = []
    risk_weight_rows = []
    completed = {
        (row["dataset"], row["attack"], row["detector"], row["strategy"], int(row["fold"]))
        for row in metrics
    }
    for dataset_index, dataset in enumerate(config["datasets"]):
        uret = bundles[(dataset, "URET")]
        columns, bounds = _uret_bounds(config, uret, synthetic)
        strata = patient_strata(uret)
        folds = make_patient_folds(uret, int(config["outer_folds"]), int(config["fold_seeds"][0]))
        if len(folds) != int(config["outer_folds"]):
            raise ValueError(f"{dataset} cannot provide the required five stratified outer folds")
        for fold, (outer_train, outer_test) in enumerate(folds):
            assert_patient_disjoint(outer_train, outer_test)
            inner_train, inner_validation = make_inner_split(
                outer_train, strata, int(config["fold_seeds"][fold])
            )
            assert_patient_disjoint(inner_train, inner_validation)
            assert_patient_disjoint(inner_train, outer_test)
            assert_patient_disjoint(inner_validation, outer_test)
            for role, patient_group in (
                ("inner_train", inner_train),
                ("inner_validation", inner_validation),
                ("outer_test", outer_test),
            ):
                split_rows.extend(
                    {"dataset": dataset, "fold": fold, "role": role, "patient_id": patient}
                    for patient in patient_group
                )
            inner_rows = uret.rows_for(inner_train)
            weights, scales = _fit_risk(uret, inner_rows, columns, config)
            for position, (column, weight, scale) in enumerate(zip(columns, weights, scales)):
                risk_weight_rows.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "risk_column": int(column),
                        "base_feature_index": int(uret.risk_feature_indices[column]),
                        "feature_name": uret.risk_feature_names[column],
                        "weight": float(weight),
                        "scale": float(scale),
                        "bound_lower": bounds[position].lower,
                        "bound_upper": bounds[position].upper,
                    }
                )
            train_profiles = _profiles(uret, inner_rows, columns, weights, scales, bounds)
            cluster_result = _cluster_less_vulnerable(
                train_profiles, config, int(config["fold_seeds"][fold])
            )
            less_vulnerable = set(cluster_result.less_vulnerable)
            cluster_rows.extend(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "patient_id": patient,
                    "impact": record["impact"],
                    "cluster": "less_vulnerable" if patient in less_vulnerable else "more_vulnerable",
                    "clustering_mode": cluster_result.mode,
                    "reference_patient": patient in cluster_result.reference_patients,
                }
                for patient, record in train_profiles.items()
            )

            for strategy_index, strategy in enumerate(config["strategies"]):
                training_values, training_ids = _training_rows(
                    uret,
                    inner_train,
                    strategy=strategy,
                    less_vulnerable=less_vulnerable,
                    seed=int(config["seed"]) + dataset_index * 1000 + fold * 10 + strategy_index,
                )
                for detector_index, detector in enumerate(config["detectors"]):
                    base_seed = int(config["seed"]) + dataset_index * 10000 + fold * 100 + detector_index
                    training = _detector_training(
                        training_values,
                        training_ids,
                        detector,
                        config,
                        strategy=strategy,
                        seed=base_seed,
                    )
                    shared_model = None
                    shared_fit_seconds = 0.0
                    shared_cached = False
                    if detector != "OneClassSVM":
                        cache = _model_cache_path(result_dir, dataset, fold, strategy, detector)
                        shared_model, shared_fit_seconds, shared_cached = _fit_cached_detector(
                            cache, detector, training, config, base_seed, resume=resume
                        )
                    for attack in config["attacks"]:
                        key = (dataset, attack, detector, strategy, fold)
                        raw_path = _raw_score_path(result_dir, *key)
                        if key in completed and raw_path.exists():
                            continue
                        attack_bundle = bundles[(dataset, attack)]
                        validation, validation_labels, validation_owners = _evaluation_rows(
                            attack_bundle,
                            inner_validation,
                            sequence_length=config.get("sequence_lengths", {}).get(detector),
                            left_pad=detector == "LSTMAE",
                            max_pairs=config.get("sampling", {}).get("max_evaluation_pairs"),
                            seed=base_seed + config["attacks"].index(attack) * 10 + 1,
                        )
                        testing, test_labels, test_owners = _evaluation_rows(
                            attack_bundle,
                            outer_test,
                            sequence_length=config.get("sequence_lengths", {}).get(detector),
                            left_pad=detector == "LSTMAE",
                            max_pairs=config.get("sampling", {}).get("max_evaluation_pairs"),
                            seed=base_seed + config["attacks"].index(attack) * 10 + 2,
                        )
                        if detector == "OneClassSVM":
                            nu, model, fit_seconds, cached = _select_ocsvm_nu(
                                result_dir,
                                dataset,
                                attack,
                                fold,
                                strategy,
                                training,
                                validation,
                                validation_labels,
                                config,
                                base_seed,
                                resume,
                            )
                        else:
                            nu = float("nan")
                            model, fit_seconds, cached = shared_model, shared_fit_seconds, shared_cached
                        validation_scores = model.score(validation)
                        test_scores = model.score(testing)
                        auprc = prevalence_standardized_auprc(
                            test_labels, test_scores, float(config["target_prevalence"])
                        )
                        recall = recall_at_fpr(
                            validation_labels,
                            validation_scores,
                            test_labels,
                            test_scores,
                            float(config["max_fpr"]),
                        )
                        raw_path.parent.mkdir(parents=True, exist_ok=True)
                        pd.concat(
                            [
                                pd.DataFrame(
                                    {
                                        "split": "validation",
                                        "patient_id": validation_owners,
                                        "label": validation_labels,
                                        "score": validation_scores,
                                    }
                                ),
                                pd.DataFrame(
                                    {
                                        "split": "test",
                                        "patient_id": test_owners,
                                        "label": test_labels,
                                        "score": test_scores,
                                    }
                                ),
                            ],
                            ignore_index=True,
                        ).assign(
                            dataset=dataset,
                            attack=attack,
                            detector=detector,
                            strategy=strategy,
                            fold=fold,
                        ).to_csv(raw_path, index=False, compression="gzip")
                        metrics = [row for row in metrics if (
                            row["dataset"], row["attack"], row["detector"], row["strategy"], int(row["fold"])
                        ) != key]
                        metrics.append(
                            {
                                "dataset": dataset,
                                "attack": attack,
                                "detector": detector,
                                "strategy": strategy,
                                "fold": fold,
                                "auprc_5pct": auprc,
                                "recall_at_5pct_fpr": recall,
                                "selected_nu": nu,
                                "fit_seconds": fit_seconds,
                                "fit_loaded_from_cache": cached,
                                "n_training_examples": len(training),
                                "n_validation_benign": int(np.sum(validation_labels == 0)),
                                "n_validation_adversarial": int(np.sum(validation_labels == 1)),
                                "n_test_benign": int(np.sum(test_labels == 0)),
                                "n_test_adversarial": int(np.sum(test_labels == 1)),
                            }
                        )
                        pd.DataFrame(metrics).sort_values(
                            ["dataset", "attack", "detector", "strategy", "fold"]
                        ).to_csv(metrics_path, index=False)

    pd.DataFrame(split_rows).drop_duplicates().to_csv(result_dir / "patient_splits.csv", index=False)
    pd.DataFrame(cluster_rows).drop_duplicates().to_csv(result_dir / "risk_clusters.csv", index=False)
    pd.DataFrame(risk_weight_rows).drop_duplicates().to_csv(result_dir / "risk_weights.csv", index=False)

    metrics_frame = pd.read_csv(metrics_path)
    expected = (
        len(config["datasets"])
        * len(config["attacks"])
        * len(config["detectors"])
        * len(config["strategies"])
        * int(config["outer_folds"])
    )
    if len(metrics_frame) != expected or not np.isfinite(
        metrics_frame[["auprc_5pct", "recall_at_5pct_fpr"]].to_numpy(dtype=float)
    ).all():
        raise AssertionError(f"expected {expected} finite evaluation cells, found {len(metrics_frame)}")
    left = metrics_frame[metrics_frame.strategy == "roast"]
    right = metrics_frame[metrics_frame.strategy == "all_benign"]
    keys = ["dataset", "attack", "detector", "fold"]
    paired = left.merge(right, on=keys, suffixes=("_roast", "_baseline"), validate="one_to_one")
    paired["delta_auprc"] = paired.auprc_5pct_roast - paired.auprc_5pct_baseline
    paired["delta_recall_at_fpr"] = (
        paired.recall_at_5pct_fpr_roast - paired.recall_at_5pct_fpr_baseline
    )
    paired.to_csv(result_dir / "paired_differences.csv", index=False)
    summaries = _hierarchical_summaries(paired, config)
    summaries.to_csv(result_dir / "hierarchical_bootstrap.csv", index=False)

    tests = []
    for cell, group in paired.groupby(["dataset", "attack", "detector"]):
        statistic, p_value = ttest_rel(group.auprc_5pct_roast, group.auprc_5pct_baseline)
        tests.append(
            {
                "dataset": cell[0],
                "attack": cell[1],
                "detector": cell[2],
                "mean_delta_auprc": group.delta_auprc.mean(),
                "t_statistic": statistic if np.isfinite(statistic) else 0.0,
                "p_value": p_value if np.isfinite(p_value) else 1.0,
            }
        )
    tests_frame = pd.DataFrame(tests)
    tests_frame["p_value_bh"] = benjamini_hochberg(tests_frame.p_value)
    tests_frame.to_csv(result_dir / "cell_tests.csv", index=False)
    cell_trace = (
        paired.groupby(["dataset", "attack", "detector"], as_index=False)[
            ["delta_auprc", "delta_recall_at_fpr"]
        ]
        .mean()
        .assign(point_type="detector_attack_cell")
    )
    summary_trace = summaries.rename(
        columns={
            "metric": "summary_metric",
            "estimate": "summary_estimate",
            "ci_low": "summary_ci_low",
            "ci_high": "summary_ci_high",
        }
    ).assign(point_type="hierarchical_summary")
    pd.concat([cell_trace, summary_trace], ignore_index=True, sort=False).assign(
        source_row=lambda value: np.arange(len(value))
    ).to_csv(result_dir / "figure_trace.csv", index=False)
    plot_discrimination(
        paired,
        _figure_path(config, "discrimination"),
        bootstrap_iterations=int(config["bootstrap_iterations"]),
        seed=int(config["seed"]),
        synthetic=synthetic,
        summaries=summaries,
        note=config.get("figure_note"),
    )
    return metrics_frame


def _lifecycle_training(uret, patients, less_vulnerable, strategy, detector, config, seed):
    rows = uret.rows_for(patients)
    if strategy == "all_benign":
        values = uret.detector_benign[rows]
        ids = uret.patient_ids[rows].astype(str)
    else:
        lv_rows = rows & np.isin(uret.patient_ids.astype(str), np.asarray(sorted(less_vulnerable)))
        changed = _changed_rows(uret, lv_rows)
        benign = uret.detector_benign[lv_rows]
        benign_ids = uret.patient_ids[lv_rows].astype(str)
        adversarial = uret.detector_adversarial[lv_rows][changed]
        adversarial_ids = uret.patient_ids[lv_rows].astype(str)[changed]
        rng = np.random.default_rng(seed)
        selected = rng.choice(
            len(adversarial), size=len(benign), replace=len(adversarial) < len(benign)
        )
        values = np.concatenate([benign, adversarial[selected]])
        ids = np.concatenate([benign_ids, np.char.add(adversarial_ids[selected], "::oe")])
    return _detector_training(values, ids, detector, config)


def run_break_even(config, bundles, *, resume=False, synthetic=False):
    """Time three complete URET profiling and five-detector training lifecycles."""

    result_dir = _results_dir(config) / "break_even"
    result_dir.mkdir(parents=True, exist_ok=True)
    timing_path = result_dir / "training_timings.csv"
    overhead_path = result_dir / "overhead_timings.csv"
    patient_timing_path = result_dir / "patient_attack_timings.csv"
    timing_rows = (
        pd.read_csv(timing_path).to_dict("records") if resume and timing_path.exists() else []
    )
    overhead_rows = (
        pd.read_csv(overhead_path).to_dict("records") if resume and overhead_path.exists() else []
    )
    patient_timing_rows = (
        pd.read_csv(patient_timing_path).to_dict("records")
        if resume and patient_timing_path.exists()
        else []
    )
    completed = {
        (row["dataset"], int(row["repetition"]), row["strategy"], row["detector"])
        for row in timing_rows
    }
    for dataset_index, dataset in enumerate(config["datasets"]):
        uret = bundles[(dataset, "URET")]
        less_path = result_dir / f"{dataset}_less_vulnerable.csv"
        existing_overhead = [row for row in overhead_rows if row["dataset"] == dataset]
        if resume and existing_overhead and less_path.exists():
            less_vulnerable = set(pd.read_csv(less_path).patient_id.astype(str))
        else:
            columns, bounds = _uret_bounds(config, uret, synthetic)
            all_rows = np.ones(len(uret.patient_ids), dtype=bool)
            synchronize_accelerator()
            start = time.perf_counter()
            weights, scales = _fit_risk(uret, all_rows, columns, config)
            profiles = _profiles(uret, all_rows, columns, weights, scales, bounds)
            synchronize_accelerator()
            profile_seconds = time.perf_counter() - start
            start = time.perf_counter()
            cluster_result = _cluster_less_vulnerable(
                profiles, config, int(config["seed"]) + dataset_index
            )
            less_vulnerable = set(cluster_result.less_vulnerable)
            clustering_seconds = time.perf_counter() - start
            attack_by_patient = dict(
                zip(uret.timing_patient_ids.astype(str), np.asarray(uret.attack_seconds, dtype=float))
            )
            overhead_rows = [row for row in overhead_rows if row["dataset"] != dataset]
            overhead_rows.append(
                {
                    "dataset": dataset,
                    "attack_simulation_seconds": sum(attack_by_patient.values()),
                    "risk_profile_seconds": profile_seconds,
                    "clustering_seconds": clustering_seconds,
                    "clustering_mode": cluster_result.mode,
                    "clustering_reference_patients": len(cluster_result.reference_patients),
                    "overhead_seconds": sum(attack_by_patient.values()) + profile_seconds + clustering_seconds,
                }
            )
            patient_timing_rows = [
                row for row in patient_timing_rows if row["dataset"] != dataset
            ]
            patient_timing_rows.extend(
                {"dataset": dataset, "patient_id": patient, "attack_seconds": seconds}
                for patient, seconds in attack_by_patient.items()
            )
            pd.DataFrame(
                {
                    "patient_id": sorted(less_vulnerable),
                    "reference_patient": [
                        patient in cluster_result.reference_patients
                        for patient in sorted(less_vulnerable)
                    ],
                }
            ).to_csv(less_path, index=False)
            pd.DataFrame(overhead_rows).to_csv(overhead_path, index=False)
            pd.DataFrame(patient_timing_rows).to_csv(patient_timing_path, index=False)
        for repetition in range(int(config["timing_repetitions"])):
            order = [
                (strategy_index, strategy, detector_index, detector)
                for strategy_index, strategy in enumerate(config["strategies"])
                for detector_index, detector in enumerate(config["detectors"])
            ]
            order_rng = np.random.default_rng(
                int(config["seed"]) + dataset_index * 1000 + repetition
            )
            order_rng.shuffle(order)
            for run_order, (strategy_index, strategy, detector_index, detector) in enumerate(order):
                key = (dataset, repetition, strategy, detector)
                if key in completed:
                    continue
                seed = (
                    int(config["seed"])
                    + dataset_index * 10000
                    + repetition * 100
                    + strategy_index * 10
                    + detector_index
                )
                training = _lifecycle_training(
                    uret, uret.patients, less_vulnerable, strategy, detector, config, seed
                )
                parameters = config.get("detector_parameters", {}).get(detector, {})
                nu = 0.05 if detector == "OneClassSVM" else None
                model = make_detector(detector, seed=seed, parameters=parameters, nu=nu)
                synchronize_accelerator()
                start = time.perf_counter()
                model.fit(training)
                synchronize_accelerator()
                elapsed = time.perf_counter() - start
                timing_rows.append(
                    {
                        "dataset": dataset,
                        "repetition": repetition,
                        "strategy": strategy,
                        "detector": detector,
                        "seconds": elapsed,
                        "training_examples": len(training),
                        "run_order": run_order,
                    }
                )
                completed.add(key)
                pd.DataFrame(timing_rows).to_csv(timing_path, index=False)

    timings = pd.DataFrame(timing_rows)
    overhead = pd.DataFrame(overhead_rows)
    patient_timings = pd.DataFrame(patient_timing_rows)
    timings.to_csv(timing_path, index=False)
    overhead.to_csv(overhead_path, index=False)
    patient_timings.to_csv(patient_timing_path, index=False)
    records = []
    rng = np.random.default_rng(int(config["seed"]) + 883)
    for dataset in config["datasets"]:
        group = timings[timings.dataset == dataset]
        totals = group.groupby(["strategy", "repetition"]).seconds.sum().unstack(0)
        base = float(totals.all_benign.mean())
        roast = float(totals.roast.mean())
        overhead_row = overhead[overhead.dataset == dataset].iloc[0]
        overhead_value = float(overhead_row.overhead_seconds)
        cycles = break_even_cycles(overhead_value, base, roast)
        attack_times = patient_timings.loc[
            patient_timings.dataset == dataset, "attack_seconds"
        ].to_numpy(dtype=float)
        boot = []
        for _ in range(int(config["bootstrap_iterations"])):
            attack_total = float(np.sum(rng.choice(attack_times, len(attack_times), replace=True)))
            fixed = float(overhead_row.risk_profile_seconds + overhead_row.clustering_seconds)
            sampled_base = float(rng.choice(totals.all_benign))
            sampled_roast = float(rng.choice(totals.roast))
            boot.append(break_even_cycles(attack_total + fixed, sampled_base, sampled_roast))
        ordered_boot = np.sort(np.asarray(boot, dtype=float))
        low_index = int(np.floor(0.025 * (len(ordered_boot) - 1)))
        high_index = int(np.ceil(0.975 * (len(ordered_boot) - 1)))
        low, high = ordered_boot[low_index], ordered_boot[high_index]
        records.append(
            {
                "dataset": dataset,
                "cycles": cycles,
                "ci_low": float(low),
                "ci_high": float(high),
                "overhead_seconds": overhead_value,
                "baseline_seconds": base,
                "roast_seconds": roast,
                "training_reduction": base - roast,
            }
        )
    records_frame = pd.DataFrame(records)
    records_frame.to_csv(result_dir / "aggregate.csv", index=False)
    records_frame.assign(source_row=np.arange(len(records_frame))).to_csv(
        result_dir / "figure_trace.csv", index=False
    )
    plot_break_even(records_frame, _figure_path(config, "break-even"), synthetic=synthetic)
    return records_frame


def run_experiments(config, bundles, experiment, *, resume=False, synthetic=False):
    outputs = {}
    if experiment in ("risk-validity", "all"):
        outputs["risk-validity"] = run_risk_validity(
            config, bundles, resume=resume, synthetic=synthetic
        )
    if experiment in ("discrimination", "all"):
        outputs["discrimination"] = run_discrimination(
            config, bundles, resume=resume, synthetic=synthetic
        )
    if experiment in ("break-even", "all"):
        outputs["break-even"] = run_break_even(
            config, bundles, resume=resume, synthetic=synthetic
        )
    return outputs
