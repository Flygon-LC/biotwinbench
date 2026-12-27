"""Independent small-sample checks for the aggregate birth-tissue study."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_birth import birth_score
from studies.telomere.birth import evaluate, subsets


class BirthTests(unittest.TestCase):
    def test_rejects_invalid(self):
        for args in [
            (0, 0, 1, 0.2),
            (0, 0, 0, float("nan")),
            (0, 0, 0, 0.2, 2),
            (0, 0, 0, -0.2),
        ]:
            with self.assertRaises(ValueError):
                birth_score(*args)
        with self.assertRaises(ValueError):
            subsets.bounds(np.ones((4, 2)), 3)
        with self.assertRaises(ValueError):
            subsets.panel(b"")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "PMC7808927.1.pdf").write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                evaluate.read_panel(Path(tmp), False)

    def test_zero_residual(self):
        self.assertEqual(birth_score(1, 0.5, 0.5, 0.2), 1)
        self.assertEqual(birth_score(1, 3, 0.5, 0, 0.62), 0.62)

    def test_every_subset(self):
        rng = np.random.default_rng(83)
        for rho in (0.2, 0.65, 0.97):
            x = np.linspace(-5, 5, 12)
            y = x * rho + 1.5 * rng.normal(size=len(x))
            xy = np.column_stack([x, y])
            labels = np.arange(len(x)) % 2
            for grouped in (False, True):
                lo, hi = subsets.bounds(
                    xy, 10, 0.02, (labels, [5, 5]) if grouped else None
                )
                for ids in itertools.combinations(range(len(x)), 10):
                    if grouped and sum(labels[list(ids)]) != 5:
                        continue
                    for p in (xy, xy + rng.choice([-0.02, 0.02], size=xy.shape)):
                        r = np.corrcoef(p[list(ids)].T)[0, 1]
                        self.assertLessEqual(lo, r)
                        self.assertGreaterEqual(hi, r)

    def test_nominal_tail(self):
        # With n=5, r is uniform on [-1,1] under this null.
        self.assertAlmostEqual(evaluate.null_tail(0.64, 5), 0.2)
        self.assertAlmostEqual(evaluate.null_tail(0.05111821, 242), 0.00040381, 7)

    def test_plot_free_floor(self):
        for a, b in itertools.product((0.555, 0.565), (0.595, 0.605)):
            c = a / b
            r2 = (b - a * c) ** 2 / ((1 - a * a) * (1 - c * c))
            self.assertAlmostEqual(r2, evaluate.partial_floor(a, b))
        self.assertEqual(evaluate.partial_floor(0.66, 0.5), 0)

    def test_direct_forecasts_inside_bounds(self):
        # Construct centered vectors with the desired moments. Do not use the
        # analytic score formula as the truth in this check.
        k, d = 0.168531, 0.62975244
        for domain in ((0.5248, 0.90162), (0.6278, 0.8604)):
            report = evaluate.compare(domain, k, d)
            for a, b, c in itertools.product(
                (0.555, 0.565), (0.595, 0.605), np.linspace(*domain, 11)
            ):
                mat = np.array([[1, a, c], [a, 1, b], [c, b, 1]])
                v = np.linalg.cholesky(mat) * np.sqrt(3)
                x, p, y = np.column_stack((v, -v))
                z = np.array([birth_score(i, j, a, k) for i, j in zip(x, p)])
                z2 = np.array([birth_score(i, j, a, k, d) for i, j in zip(x, p)])

                def fit(x, y=y):
                    return x @ np.linalg.lstsq(x, y, rcond=None)[0]

                def mse(t, y=y):
                    return np.mean((t - y) ** 2)

                def corr(t, y=y):
                    return np.corrcoef(t, y)[0, 1]

                def check(key, value, report=report):
                    lo, hi = report[key]
                    self.assertTrue(lo - 1e-10 <= value <= hi + 1e-10, (key, value))

                controls = {
                    "cord": x,
                    "placenta": p,
                    "mean": (x + p) / 2,
                    "joint_oracle": fit(np.stack([x, p], axis=1)),
                }
                for name, t in controls.items():
                    check("r_gain_vs_" + name, corr(z) - corr(t))
                check(
                    "residual_fraction_saved_after_rescaling",
                    1 - mse(fit(z[:, None])) / mse(c * x),
                )
                check("standard_mse_saved_vs_optimal_cord", mse(c * x) - mse(z2))
                check("standard_mse_saved_vs_transferred_cord", mse(d * x) - mse(z2))
                check(
                    "oracle_addon_fraction_saved",
                    1 - mse(c * x + k * (p - a * x)) / mse(c * x),
                )

    def test_static_factor_is_observationally_equivalent(self):
        domain = (0.5248, 0.90162)
        test = evaluate.static_explanation(domain)
        self.assertTrue(test["covers_entire_box"])
        for a, b, c in itertools.product((0.555, 0.565), (0.595, 0.605), domain):
            vec = np.sqrt([a * c / b, a * b / c, b * c / a])
            covariance = np.outer(vec, vec) + np.diag(1 - vec**2)
            np.testing.assert_allclose(covariance, [[1, a, c], [a, 1, b], [c, b, 1]])
            for name, val in zip(("cord", "placenta", "followup"), vec):
                lo, hi = test["squared_loadings"][name]
                self.assertTrue(lo - 1e-12 <= val**2 <= hi + 1e-12)
        self.assertFalse(evaluate.static_explanation((0.50, 0.99))["covers_entire_box"])

    def test_archive_does_not_hide_failures(self):
        out = json.loads((evaluate.HERE / "results.json").read_text())
        self.assertGreater(out["main"]["r_gain_vs_cord"][0], 0)
        self.assertLess(out["main"]["r_gain_vs_mean"][0], 0)
        self.assertLess(out["plot_stress"]["r_gain_vs_cord"][0], 0)
        self.assertLess(out["main"]["standard_mse_saved_vs_optimal_cord"][0], 0)
        self.assertEqual(sum(out["grouped_counts"]), 242)
        self.assertEqual(out["sampling_sensitivity"]["population_floor"], 0)
