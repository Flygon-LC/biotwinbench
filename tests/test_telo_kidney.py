"""Independent checks of the two cystatin C covariance completions."""

import json
import unittest

import numpy as np
from scipy.stats import t as student

from studies.telomere.cardiorenal import kidney


def residual(vector, controls):
    return vector - controls @ np.linalg.lstsq(controls, vector, rcond=None)[0]


def r(x, y):
    return x @ y / (np.linalg.norm(x) * np.linalg.norm(y))


def p(corr, df):
    return 2 * student.sf(abs(corr) * np.sqrt(df / (1 - corr**2)), df)


class TestKidney(unittest.TestCase):
    def test_witnesses_reproduce_published_summaries(self):
        # The Cholesky rows have inner products equal to the covariances.
        for matrix in kidney.witnesses():
            t0, t1, y0, y1, age = np.linalg.cholesky(matrix)
            d, e = t1 - t0, y1 - y0
            sd = np.linalg.norm([t0, t1, y0, y1, age], axis=1)
            np.testing.assert_array_equal(np.round(sd, 2), [0.64, 0.57, 0.13, 0.15, 13])
            coeff = np.array(
                [
                    r(t0, y0),
                    r(t1, y1),
                    r(d, t0),
                    r(d, t1),
                    r(d, y0),
                    r(d, y1),
                    r(d, e),
                    r(t0, e),
                    r(t1, e),
                ]
            )
            np.testing.assert_array_equal(
                np.round(coeff, 3),
                [-0.219, -0.433, -0.495, -0.234, 0.202, 0.232, 0.068, -0.331, -0.348],
            )
            np.testing.assert_array_equal(
                np.round(p(coeff, 78), 3),
                [0.051, 0.0, 0.0, 0.037, 0.072, 0.038, 0.552, 0.003, 0.002],
            )
            np.testing.assert_array_equal(
                np.round([r(age, t0), r(age, t1)], 3), [-0.571, -0.590]
            )
            adjusted = [residual(x, age[:, None]) for x in [d, t0, t1, y1]]
            rates = np.array([r(adjusted[0], x) for x in adjusted[1:]])
            np.testing.assert_array_equal(np.round(rates[:2], 3), [-0.502, -0.179])
            np.testing.assert_array_equal(
                np.round(p(rates, 77), 3), [0.0, 0.114, 0.119]
            )

    def test_quartile_consistency(self):
        # One rounding-compatible perturbation of the four published quartiles.
        cell = np.array(
            [
                [7.668, 0.332, 7.390, 0.320, 8.614],
                [7.131, 0.142, 6.990, 0.212, 4.395],
                [6.722, 0.147, 6.607, 0.199, 3.581],
                [6.052, 0.305, 6.033, 0.356, 0.413],
            ]
        )
        shifts = np.array(
            [
                [-0.999, -0.999, 0.682768, 0.700177],
                [-0.998995, -0.996617, -0.998995, -0.998998],
                [-0.999, 0.060534, 0.999, 0.999],
                [-0.999, -0.80377, -0.751075, -0.998745],
                [0.007283, 0.014063, 0.017702, 0.329141],
            ]
        )
        self.assertLess(np.max(abs(shifts)), 1)
        x, sx, y, sy, test = cell.T + 0.0005 * shifts

        def var(m, s):
            return (19 * s @ s + 20 * np.sum((m - m.mean()) ** 2)) / 79

        loss = x - y
        vx, vy, vd = var(x, sx), var(y, sy), var(loss, loss * np.sqrt(20) / test)
        cov = (vx + vy - vd) / 2
        np.testing.assert_allclose(
            kidney.witnesses()[0][:2, :2], [[vx, cov], [cov, vy]], rtol=0, atol=1e-11
        )
        self.assertEqual(round(loss.mean() * 1000), 138)
        self.assertAlmostEqual(loss.mean() * np.sqrt(80 / vd), 6.738, places=3)
        np.testing.assert_array_equal(np.round([x.mean(), y.mean()], 2), [6.89, 6.76])

    def test_change_and_level_fits(self):
        report = kidney.analyze()
        first, second = kidney.witnesses()
        differences = np.argwhere(first != second)
        self.assertEqual(sorted(map(tuple, differences)), [(2, 4), (4, 2)])
        for v, example in zip((first, second), report["age_and_baseline_examples"]):
            t0, _, y0, y1, age = np.linalg.cholesky(v)
            for y in (y1, y1 - y0):
                for controls, expected in [
                    (y0[:, None], report["baseline_only_example_gain_pct"]),
                    (np.column_stack([y0, age]), example["rmse_gain_pct"]),
                ]:
                    base = np.linalg.norm(residual(y, controls))
                    plus = np.linalg.norm(residual(y, np.column_stack([controls, t0])))
                    self.assertAlmostEqual(100 * (1 - plus / base), expected, places=6)
        self.assertEqual(report["age_and_baseline_examples"][0]["rmse_gain_pct"], 0)
        self.assertGreater(report["age_and_baseline_examples"][1]["rmse_gain_pct"], 2.5)

    def test_bounds_and_output(self):
        result = kidney.analyze()
        self.assertEqual(
            result, json.loads(json.dumps(kidney.analyze(), allow_nan=False))
        )
        lo, hi = result["r_only"]["rmse_gain_pct"]
        tighter = result["r_and_p"]["rmse_gain_pct"]
        self.assertTrue(
            8.72
            < lo
            < tighter[0]
            < result["baseline_only_example_gain_pct"]
            < tighter[1]
            < hi
            < 9.93
        )
        for label in ("r_only", "r_and_p"):
            for interval in result[label].values():
                self.assertLess(interval[0], interval[1])
                self.assertEqual(interval, [round(v, 6) for v in interval])
