"""Synthetic and aggregate regression tests for the TERRA study."""

import itertools
import json
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_transcript as m


class Transcript(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(48)

    def test_ridge(self):
        a, b = self.rng.normal(size=(2, 12, 3))
        y = self.rng.normal(size=12)
        chrom = np.repeat(np.arange(6), 2)
        out = m.transfer(chrom, a, b, y)[0]
        for k in np.unique(chrom):
            outer = chrom != k

            def pred(train, target, penalty):
                z = a[train]
                avg = z.mean(0)
                sd = z.std(0)
                u = (z - avg) / sd
                beta = np.linalg.solve(
                    u.T @ u + len(z) * penalty * np.eye(3),
                    u.T @ (y[train] - y[train].mean()),
                )
                return y[train].mean() + (target - avg) / sd @ beta

            losses = []
            grid = [0.01, 0.1, 1.0, 10.0, 100.0]
            for penalty in grid:
                err = 0
                for j in np.unique(chrom[outer]):
                    p = pred(outer & (chrom != j), a[chrom == j], penalty)
                    err += np.sum((y[chrom == j] - p) ** 2)
                losses.append(err)
            np.testing.assert_allclose(
                out[~outer], pred(outer, b[~outer], grid[np.argmin(losses)])
            )
            altered = y.copy()
            altered[~outer] += 5
            np.testing.assert_allclose(
                out[~outer], m.transfer(chrom, a, b, altered)[0, ~outer]
            )

    def test_duplicate_groups(self):
        x = self.rng.normal(size=(12, 3))
        x[:, 0] = 1
        c = np.repeat(np.arange(6), 2)
        y = self.rng.normal(size=12)
        p = m.transfer(c, np.stack([x, x]), np.stack([x, x]), y)
        np.testing.assert_allclose(p[0], p[1])
        with self.assertRaises(ValueError):
            m.transfer(c, x, x, y * np.nan)

    def test_adjustment(self):
        age = np.array([31, 31, 31, 60, 60, 70])
        source = np.array([0, 0, 1, 0, 1, 1])
        values = np.array([1.0, 0.0, 3.0, 1.0, 3.0, 4.0])
        result = m.source_bounds(age, values, source, 60)
        x = np.column_stack([np.ones(len(age)), age >= 60, source])
        choices = []
        for a in itertools.permutations(values[:3]):
            for b in itertools.permutations(values[3:5]):
                choices.append((np.linalg.pinv(x) @ np.array([*a, *b, 4]))[1])
        np.testing.assert_allclose([min(choices), max(choices)], result["adjusted"])
        self.assertIsNone(m.source_bounds(age, values, age >= 60, 60)["adjusted"])

    def test_box(self):
        form = np.array([[1.0, -0.5, 0], [-0.5, 1.0, 0], [0, 0, -2.0]])
        self.assertEqual(m.box_extrema(form, np.zeros(2), np.ones(2)), (-1.25, 1.0))
        lo, hi = m.gain_envelope(np.eye(3), 0.8 * np.eye(3), np.zeros(2), np.ones(2))
        np.testing.assert_allclose([lo, hi], 20.0)
        with self.assertRaises(ValueError):
            m.box_extrema(np.eye(6), np.zeros(5), np.ones(5))

    def test_quadratic(self):
        n = 15
        age = np.arange(n)
        design = np.c_[age, np.ones(n)]
        y = self.rng.normal(size=(n, 5))
        theta = np.r_[1.0, self.rng.random(4)]
        target = y @ theta
        form = m.error_forms(age, design, y, age // 3)
        total = 0.0
        for j in range(5):
            train = age // 3 != j
            total += np.sum(
                (
                    design[~train] @ np.linalg.pinv(design[train]) @ target[train]
                    - target[~train]
                )
                ** 2
            )
        self.assertAlmostEqual(total, theta @ form @ theta)
        c = m.correlation_form(age, y, abs(np.corrcoef(age, target)[0, 1]))
        self.assertAlmostEqual(theta @ c @ theta, 0.0)

    def test_constraint(self):
        base = np.diag([1.0, 0])
        alt = np.diag([0.0, 1.0])
        constraint = np.diag([-0.25, 1.0])
        q = m.certified_gain(base, alt, constraint, np.zeros(1), np.ones(1))
        self.assertLessEqual(q["gain_floor"], 75.0)
        self.assertGreater(q["gain_floor"], 60.0)

    def test_analytic_deletion(self):
        x = self.rng.normal(size=22)
        g = np.arange(22) % 2
        y = x + self.rng.normal(size=22) + g * 5.0
        results = m.association(x, y, g, self.rng)

        def error(z):
            sq = 0
            for i in range(len(x)):
                train = np.arange(len(x)) != i
                sq += (z[i] @ np.linalg.pinv(z[train]) @ y[train] - y[i]) ** 2
            return sq

        self.assertAlmostEqual(
            results["added_gain"],
            100
            * (
                1
                - error(np.c_[g, np.ones(len(x)), x]) / error(np.c_[g, np.ones(len(x))])
            ),
        )

    def test_aggregate(self):
        root = Path(__file__).resolve().parents[1] / "studies/telomere/transcript"
        d = json.loads((root / "origin.json").read_text())
        self.assertEqual(d["Blood"]["groups"]["Sorted"], [44, 128, 0])
        self.assertEqual(d["Blood"]["groups"]["iPSC"], [0, 27, 23])
        a, b = d["Blood"]["witness"]["adjusted"]
        self.assertTrue(a < 0 < b)
        self.assertEqual(round(d["Blood"]["witness"]["r"], 4), 0.3141)
        self.assertGreater(d["Fibroblast"]["axis"]["adjusted"][0], 0.0)
        p = json.loads((root / "late.json").read_text())
        self.assertGreater(p["completions"]["middle"]["decade"], 0)
        self.assertLess(p["completions"]["extreme"]["decade"], 0)

    def test_all_missing_values(self):
        from studies.telomere.transcript.witness import visible

        age = np.array([32] * 6 + [44] * 4 + [60, 70])
        stem = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1])
        source = np.where(stem, "iPSC", "Sorted")
        obs = {32: [8, 7, 1, 3], 44: [9, 1, 2, 6], 60: [5], 70: [4]}
        pred = visible(age, source, obs)
        self.assertEqual(pred["swaps"], 3)
        # Use all rows and refit the joint regression for every allocation.
        for unknown in [[0, 0], [20, 20], [-101, 405]]:
            y = np.r_[obs[32], unknown, obs[44], 5, 4]
            values = []
            for a, b in itertools.product(
                itertools.combinations(range(4), 2),
                itertools.combinations(range(6, 10), 3),
            ):
                flag = np.zeros(len(age))
                flag[list(a + b + (10, 11))] = 1
                design = np.c_[np.ones(len(age)), flag, age >= 60]
                values.append(np.linalg.lstsq(design, y, rcond=None)[0][-1])
            np.testing.assert_allclose([min(values), max(values)], pred["adjusted"])
        with self.assertRaises(ValueError):
            visible(age, source, {**obs, 44: [1, 2]})
        with self.assertRaises(ValueError):
            visible(age, source, {**obs, 60: []})

    def test_display_matches_constructive_check(self):
        root = Path(__file__).resolve().parents[1] / "studies/telomere/transcript"
        blood = json.loads((root / "origin.json").read_text())["Blood"]
        proof = blood["visible"]
        self.assertEqual(
            [proof[k] for k in ("unassigned", "adult", "older", "swaps")],
            [24, 27, 23, 15],
        )
        self.assertGreater(proof["after_four"], 0.02)
        html = (root / "demo.html").read_text()
        for n in [*proof["adjusted"], proof["after_four"], blood["witness"]["pooled"]]:
            self.assertIn(f"{n:+.2f}".replace("-", "−"), html)
