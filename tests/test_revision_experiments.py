"""Unit and smoke coverage for the focused revision experiments."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from revision_experiments.config import load_config
from revision_experiments.clustering import cluster_profiles
from revision_experiments.core import (
    AttackBound,
    break_even_cycles,
    compute_patient_risk,
    parse_uret_bounds,
    prevalence_standardized_auprc,
)
from revision_experiments.data import (
    assert_patient_disjoint,
    make_inner_split,
    make_patient_folds,
    make_synthetic_bundles,
    patient_strata,
)
from revision_experiments.detectors import make_detector, patient_windows
from revision_experiments.runner import run_discrimination


ROOT = Path(__file__).resolve().parents[1]


class RiskCalculationTests(unittest.TestCase):
    def test_multifeature_impact_and_nearest_band_distance(self):
        result = compute_patient_risk(
            benign=np.asarray([[0.0, 2.0], [1.0, 4.0]]),
            adversarial=np.asarray([[1.0, 4.0], [3.0, 0.0]]),
            patient_ids=np.asarray(["a", "b"]),
            weights=np.asarray([0.25, 0.75]),
            scales=np.asarray([1.0, 2.0]),
            bounds=(AttackBound(0, 0.0, 2.0), AttackBound(1, 0.0, 6.0)),
        )
        self.assertAlmostEqual(result["a"]["impact"], 1.0)
        self.assertAlmostEqual(result["b"]["impact"], 4.0)
        self.assertAlmostEqual(result["a"]["distance"], 0.75)
        self.assertAlmostEqual(result["b"]["distance"], 1.0)

    def test_active_uret_bounds_are_parsed_and_flattened(self):
        contents = """
transformer_params:
  - data_type: number
    feature_index: [1, 5, 9]
    init_args:
      input_constraints:
        bounds: {lower: 2, upper: 8}
# - data_type: number
#   feature_index: [2]
#   init_args: {input_constraints: {bounds: {lower: 0, upper: 1}}}
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attack.yml"
            path.write_text(contents, encoding="utf-8")
            parsed = parse_uret_bounds(path, feature_stride=4)
        self.assertEqual(parsed, (AttackBound(1, 2.0, 8.0),))


class SplitAndMetricTests(unittest.TestCase):
    def setUp(self):
        self.bundle = make_synthetic_bundles(
            ["OhioT1DM"], ["URET"], patients=20, rows=12, features=3
        )[("OhioT1DM", "URET")]

    def test_outer_and_inner_splits_are_patient_disjoint(self):
        strata = patient_strata(self.bundle)
        for train, test in make_patient_folds(self.bundle, 5, 11):
            assert_patient_disjoint(train, test)
            inner_train, validation = make_inner_split(train, strata, 23)
            assert_patient_disjoint(inner_train, validation)
            assert_patient_disjoint(inner_train, test)
            assert_patient_disjoint(validation, test)

    def test_score_orientation_and_standardized_chance(self):
        labels = np.asarray([0] * 100 + [1] * 100)
        perfect = np.asarray([0.0] * 100 + [1.0] * 100)
        reversed_scores = 1.0 - perfect
        random = np.random.default_rng(7).normal(size=200)
        perfect_ap = prevalence_standardized_auprc(labels, perfect, 0.05)
        reversed_ap = prevalence_standardized_auprc(labels, reversed_scores, 0.05)
        random_ap = prevalence_standardized_auprc(labels, random, 0.05)
        chance_ap = prevalence_standardized_auprc(labels, np.zeros(200), 0.05)
        self.assertAlmostEqual(perfect_ap, 1.0)
        self.assertGreater(perfect_ap, random_ap)
        self.assertGreater(random_ap, reversed_ap)
        self.assertAlmostEqual(chance_ap, 0.05, places=12)

    def test_patient_windows_never_cross_boundaries(self):
        values = np.arange(12, dtype=float).reshape(6, 2)
        windows, owners = patient_windows(values, ["a", "a", "a", "b", "b", "b"], 2)
        self.assertEqual(list(owners), ["a", "a", "b", "b"])
        np.testing.assert_array_equal(windows[1], values[1:3])
        np.testing.assert_array_equal(windows[2], values[3:5])

    def test_large_cohort_clustering_uses_deterministic_reference_medoids(self):
        records = [
            ("low-a", [0.0, 0.1]),
            ("low-b", [0.1, 0.0]),
            ("low-c", [0.2, 0.1]),
            ("high-a", [10.0, 10.1]),
            ("high-b", [10.1, 10.0]),
            ("high-c", [10.2, 10.1]),
        ]
        first = cluster_profiles(records, exact_limit=4, reference_size=4, seed=7)
        second = cluster_profiles(records, exact_limit=4, reference_size=4, seed=7)
        self.assertEqual(first.mode, "reference_medoid_dtw")
        self.assertEqual(first, second)
        self.assertEqual(first.less_vulnerable, frozenset({"low-a", "low-b", "low-c"}))
        self.assertEqual(first.more_vulnerable, frozenset({"high-a", "high-b", "high-c"}))


class DetectorAndLifecycleTests(unittest.TestCase):
    def test_all_score_adapters_return_finite_higher_is_anomalous_scores(self):
        rng = np.random.default_rng(4)
        tabular = rng.normal(size=(24, 3))
        sequences = rng.normal(size=(12, 4, 3))
        for name in ("KNN", "OneClassSVM", "DeepSVDD", "LSTMAE", "MADGAN"):
            parameters = {
                "epochs": 1,
                "batch_size": 8,
                "learning_rate": 0.001,
                "device": "cpu",
                "hidden_dims": [8, 4],
                "hidden_size": 4,
                "allow_fallback": True,
            }
            model = make_detector(name, seed=5, parameters=parameters, nu=0.1)
            values = sequences if model.requires_sequences else tabular
            model.fit(values)
            scores = model.score(values)
            self.assertEqual(scores.shape, (len(values),), name)
            self.assertTrue(np.isfinite(scores).all(), name)

    def test_break_even_arithmetic(self):
        self.assertAlmostEqual(break_even_cycles(30.0, 20.0, 10.0), 3.0)
        self.assertTrue(np.isinf(break_even_cycles(30.0, 10.0, 10.0)))
        self.assertTrue(np.isinf(break_even_cycles(30.0, 9.0, 10.0)))

    def test_small_end_to_end_resume_covers_every_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            config = load_config(ROOT / "revision_experiments.yml", figure_dir=temporary, smoke=True)
            config["datasets"] = ["OhioT1DM"]
            config["attacks"] = ["URET"]
            config["outer_folds"] = 2
            config["fold_seeds"] = [11, 23]
            config["bootstrap_iterations"] = 20
            config["output_dir"] = str(temporary / "results")
            bundles = make_synthetic_bundles(
                config["datasets"], config["attacks"], patients=10, rows=12, features=3
            )
            first = run_discrimination(config, bundles, resume=False, synthetic=True)
            second = run_discrimination(config, bundles, resume=True, synthetic=True)
            self.assertEqual(len(first), 20)
            self.assertEqual(len(second), 20)
            self.assertEqual(set(first.detector), set(config["detectors"]))
            self.assertTrue((temporary / "prevalence_standardized_auprc.pdf").exists())
            raw_files = list((temporary / "results" / "discrimination" / "raw_scores").rglob("*.csv.gz"))
            self.assertEqual(len(raw_files), 20)
            trace = pd.read_csv(temporary / "results" / "discrimination" / "figure_trace.csv")
            self.assertEqual(len(trace), 9)


if __name__ == "__main__":
    unittest.main()
