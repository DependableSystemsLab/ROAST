import unittest

import numpy as np

from roast_core import (
    cluster_risk_profiles,
)


class ClusteringTests(unittest.TestCase):
    def test_lower_median_cluster_is_labeled_less(self):
        result = cluster_risk_profiles([
            ("low-a", [0.0, 0.1, 0.0]),
            ("low-b", [0.1, 0.0, 0.1]),
            ("high-a", [10.0, 10.1, 9.9]),
            ("high-b", [9.8, 10.2, 10.0]),
        ])
        self.assertEqual(set(result.less_vulnerable), {"low-a", "low-b"})
        self.assertEqual(set(result.more_vulnerable), {"high-a", "high-b"})
        self.assertEqual(result.distance_matrix.shape, (4, 4))

    def test_unequal_length_profiles_have_finite_exact_distances(self):
        result = cluster_risk_profiles([
            ("long-high", np.r_[np.full(504, 16.0), np.zeros(504)]),
            ("short-low-a", np.zeros(72)),
            ("short-low-b", np.full(72, 0.1)),
        ])
        self.assertTrue(np.isfinite(result.distance_matrix).all())
        np.testing.assert_allclose(result.distance_matrix, result.distance_matrix.T)

if __name__ == "__main__":
    unittest.main()
