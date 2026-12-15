"""Analytic fixtures and regressions on the checked-in guided recording."""

import csv
from pathlib import Path
import unittest

import numpy as np

from gesture.statistics import (
    coverage,
    gradient_descent,
    improvement,
    pearson,
    regression,
    r_squared,
)


class StatisticsTests(unittest.TestCase):
    def test_paired_deletion_and_pearson(self):
        x = [0, 1, 2, None, 5, np.inf, "bad"]
        y = [4, 2, 0, 3, np.nan, 7, 9]
        self.assertAlmostEqual(pearson(x, y), -1)
        coef, r2 = regression(x, y, 1)
        np.testing.assert_allclose(coef, [4, -2])
        self.assertAlmostEqual(r2, 1)
        with self.assertRaises(ValueError):
            regression(x, y[:-1], 1)

    def test_quadratic_and_poor_fit(self):
        x = np.arange(-3.0, 5.0)
        y = 3 + 2 * x - 4 * x * x
        coef, r2 = regression(x, y, 2)
        np.testing.assert_allclose(coef, [3, 2, -4])
        self.assertAlmostEqual(r2, 1)
        self.assertAlmostEqual(r_squared([1, 2, 3], [2, 2, 2]), 0)
        self.assertLess(r_squared([1, 2], [2, 1]), 0)

    def test_undefined_and_rank(self):
        for x, y in [([], []), ([1], [2]), ([1, 1], [2, 3]), ([1, 2], [3, None])]:
            self.assertTrue(np.isnan(pearson(x, y)))
            self.assertIsNone(regression(x, y, 1))
            self.assertIsNone(gradient_descent(x, y))
        self.assertIsNone(regression([1, 1, 2], [1, 2, 3], 2))
        self.assertTrue(np.isnan(regression([1, 2, 3], [0.1] * 3, 1)[1]))
        with self.assertRaises(ValueError):
            gradient_descent([0, 1], [0, 1], rate=2)

    def test_coverage_and_improvement(self):
        rows = [dict(valid=v, target_ok=t) for v, t in ["10", "11", "01", "00"]]
        self.assertEqual(coverage(rows), 25)
        self.assertTrue(np.isnan(coverage([])))
        for baseline, local in [(0, 1), (1, np.nan), (None, 1), (1, -1)]:
            self.assertTrue(np.isnan(improvement(baseline, local)))
        self.assertAlmostEqual(improvement(4, 3), 25)
        self.assertAlmostEqual(improvement(4, 5), -25)

    def test_gradient_matches_least_squares_on_recording(self):
        path = (
            Path(__file__).parents[1]
            / "benchmarks/geometry_guided_20261212_234440_418100.csv"
        )
        with path.open(newline="") as file:
            rows = [
                r
                for r in csv.DictReader(file)
                if r["mode"] == "world3d"
                and ("sideways" in r["condition"] or "Stationary" in r["condition"])
            ]
        self.assertEqual(len(rows), 365)
        x = [r["relative_tilt_deg"] for r in rows]
        y = [r["local_rms"] for r in rows]
        coef, r2 = regression(x, y, 1)
        self.assertAlmostEqual(r2, 0.942, places=3)
        np.testing.assert_allclose(gradient_descent(x, y), coef, atol=1e-10)
        self.assertAlmostEqual(coverage(rows[122:244]), 100 * 76 / 122)
