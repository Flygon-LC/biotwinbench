"""Check the blood model, selection, error weighting and report without any records."""

import json
import unittest
from itertools import combinations

import numpy as np

from biotwinbench.simulators.telomere_glycemia import (
    PENALTIES,
    exposure,
    forecast,
    turnover,
)
from studies.telomere.glycemia import demo, history, perturb, survey


class BloodTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(227)
        self.x = self.rng.normal(size=(12, 3))
        self.x[:, 2] = np.arange(12) % 2
        self.y = self.rng.normal(size=(12, 4))
        self.y[0, 0] = np.nan

    def test_response_integral(self):
        for d in (0, 7, 105, 106, 130, 198):
            h = min(d, 106)
            age = h * (np.arange(50000) + 0.5) / 50000
            excess = np.exp(-(d - age) / 30)
            for flat in [False, True]:
                weight = 1 / 106 if flat else 2 * (1 - age / 106) / 106
                self.assertAlmostEqual(
                    exposure(d, flat), h * np.mean(weight * excess), 9
                )

    def test_age_mixture_from_new_arrivals(self):
        for t, r in [(0, 78), (3, 158), (31, 78), (70, 158)]:
            time = t * (np.arange(30000) + 0.5) / 30000
            k = np.log(5) / r
            inflow = 0.1 * k * np.exp(-k * time)
            mass = 0.9 + t * inflow.mean()
            moment = 0.9 * 53 + t * np.mean(inflow * (t - time))
            np.testing.assert_allclose(
                np.exp(turnover(t, r)), [mass, moment / (53 * mass)], atol=1e-10, rtol=0
            )
        np.testing.assert_array_equal(
            turnover([0, 30], 78, removed=0), np.zeros((2, 2))
        )

    def test_domain(self):
        for value in [-1, np.inf, 106, np.nan]:
            with self.assertRaises(ValueError):
                turnover(value, 78)
        for value in [-1, 0, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                exposure(1, tau=value)
            with self.assertRaises(ValueError):
                turnover(21, value)

    def test_boundary_and_swapping(self):
        a = perturb.curves(np.array([[0, np.log(26)], [0, np.log(27)]]), 1)
        np.testing.assert_array_equal(a["reversed"], a["fixed"][::-1])
        np.testing.assert_array_equal(a["fixed"][0], a["slow"][0])

    def test_query_cannot_influence_clock_fit(self):
        x = self.rng.normal(size=(30, 5))
        x[:, 4] = np.arange(len(x))
        y = x[:, 1] + x[:, 0]
        q = x[:5].copy()
        p = forecast(x, y, q, (), "triangular")
        q[1:, :2] += 10
        self.assertAlmostEqual(forecast(x, y, q, (), "triangular")[0], p[0])

    def test_solve_independent_per_week(self):
        held = np.array([[2, 4], [1, 10]])
        for flip in (False, True):
            est = history.paths(self.x, self.y, held, flip)
            for j, key in enumerate(held):
                for t, col in enumerate(self.y.T):
                    keep = np.isfinite(col)
                    keep[key] = False
                    a = self.x[keep]
                    b = col[keep]
                    z = (a - a.mean(0)) / a.std(0)
                    q = self.x[key].copy()
                    if flip:
                        q[:, -1] = 1 - q[:, -1]
                    q = (q - a.mean(0)) / a.std(0)
                    for i, v in enumerate(PENALTIES):
                        slope = np.linalg.solve(
                            z.T @ z + v * len(a) * np.eye(3), z.T @ (b - b.mean())
                        )
                        np.testing.assert_allclose(
                            est[j, :, t, i], b.mean() + q @ slope, atol=1e-10
                        )

    def test_outer_holdout_and_deletion(self):
        p, c = history.nested(self.x, self.y, True, True)
        y = self.y.copy()
        y[3] += 100
        q, d = history.nested(self.x, y, True, True)
        for k in p:
            np.testing.assert_allclose(p[k][3], q[k][3])
        self.assertAlmostEqual(c[3], d[3])
        w = np.arange(12) != 3
        alone, _ = history.nested(self.x[w], self.y[w], False, False)
        self.assertAlmostEqual(
            c[3], np.nanmean((self.y[w] - alone[""]) ** 2, axis=1).mean()
        )

    def test_assignments_exact_with_missing_week(self):
        y = self.y[:8]

        def score(indices):
            slow = np.isin(np.arange(8), indices)
            return np.mean(
                [
                    np.nanmean(
                        (
                            y[i]
                            - np.nanmean(y[(slow == slow[i]) & (np.arange(8) != i)], 0)
                        )
                        ** 2
                    )
                    for i in range(8)
                ]
            )

        ix = (0, 3, 4)
        gap = score(ix)
        r = history.assignments(y, np.isin(np.arange(8), ix), gap)
        self.assertEqual(r["total"], 56)
        self.assertEqual(
            r["as_good"],
            sum(score(i) <= gap + 1e-14 for i in combinations(range(8), 3)),
        )

    def test_survey_fits_only_remote_donors(self):
        a = {
            k: self.rng.uniform(1, 2, 60)
            for k in ("LBXSGL", "BMXBMI", "LBXGH", "RIDAGEYR")
        }
        a.update(
            year=np.arange(60) % 2,
            RIAGENDR=self.rng.integers(1, 3, 60),
            HSQ580=np.arange(60) % 12 + 1,
        )
        shift = (a["HSQ580"] < 4) * 0.15
        changed = dict(a, LBXGH=a["LBXGH"] * np.exp(shift))
        for mode in ("linear", "quadratic"):
            np.testing.assert_allclose(
                survey.errors(changed, mode=mode) - survey.errors(a, mode=mode),
                shift,
                atol=1e-11,
            )
        files = survey.inventory()
        self.assertEqual(len(files), 10)
        self.assertEqual(sum(map(len, files.values())), 72)

    def test_archived_limits(self):
        root = demo.HERE
        self.assertEqual(demo.render(), (root / "demo.html").read_text())
        self.assertFalse(json.loads((root / "survey.json").read_text())["gain_pass"])
        self.assertFalse(
            json.loads((root / "results.json").read_text())["passes"]["telomere"]
        )
        for sample in json.loads((root / "history.json").read_text())[
            "groups"
        ].values():
            for lag in sample.values():
                self.assertFalse(lag["simulator_pass"])
