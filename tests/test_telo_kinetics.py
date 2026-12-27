"""Geometry, leakage controls, read separation and result integrity."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import linprog

from biotwinbench.simulators import telomere_kinetics as sim
from studies.telomere.kinetics import audit, demo, evaluate, limit, oracle, sources


class Kinetics(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(451)
        self.chrom = np.repeat(np.arange(4), 2)
        self.group = [np.sort(self.rng.integers(1, 200, size=40)) for i in self.chrom]
        self.x = limit.cdfs(self.group)
        self.y = self.rng.random(8)

    def test_strict_boundary(self):
        assert_allclose(
            sim.mass(np.array([5, 6, 6, 7]), [5, 6, 7, 8]), [0, 0.25, 0.75, 1.0]
        )

    def test_known_velocity(self):
        stage = [np.arange(500 + i, 3000 + i, dtype=float) for i in self.chrom]
        data = [[x - 20 * i for x in stage] for i in range(4)]
        out, coeff = sim.forecast(data, np.arange(4.0), [4.0, 5.0], self.chrom)
        assert_allclose(coeff["speed"], 20)
        assert_allclose(out["mean_shift"], out["transport"])
        assert_allclose(out["transport"], [sim.cut(stage, 1000, i, 20) for i in [4, 5]])

    def test_invalid_dates(self):
        with self.assertRaises(ValueError):
            sim.forecast([self.group] * 3, np.arange(3.0), [1.0], self.chrom)

    def test_decreasing_values_rejected(self):
        with self.assertRaises(ValueError):
            sim.forecast(
                [self.group[::-1], [a[::-1] for a in self.group], self.group],
                np.arange(3.0),
                [4.0],
                self.chrom,
            )

    def test_held_chromosome(self):
        data = [list(self.group) for _ in range(4)]
        p, a = sim.forecast(data, np.arange(4.0), [5.0], self.chrom, 100)
        for j in range(3):
            data[j][0] = data[j][0] + 100
            data[j][1] = data[j][1] + 90
        q, b = sim.forecast(data, np.arange(4.0), [5.0], self.chrom, 100)
        for key in ["transport", "mean_shift", "bands", "quadratic", "basic", "pooled"]:
            assert_allclose(p[key][:, :2], q[key][:, :2], atol=1e-6)
        self.assertEqual(a["speed"][0], b["speed"][0])

    def test_held_donor(self):
        y = self.rng.normal(0.5, 0.1, size=60)
        u = np.repeat(np.arange(6), 10)
        z = self.rng.normal(size=(60, 5))
        e = np.tile(np.eye(10), (6, 1))
        p = sim.predict_donors(z, e, u, y)
        y[:10] = 0.0
        q = sim.predict_donors(z, e, u, y)
        for k in p:
            assert_allclose(p[k][:10], q[k][:10])

    def test_mix_bound(self):
        w = self.rng.normal(size=8)
        w -= w.mean()
        for _ in range(50):
            mix = self.rng.dirichlet(np.ones(len(self.x)))
            self.assertLessEqual(mix @ self.x @ w, (self.x @ w).max() + 1e-12)
            self.assertLess(oracle.fit(self.x, mix @ self.x), 1e-6)

    def test_minimax_primal(self):
        m = len(self.x)
        x = self.x.T
        z = linprog(
            np.r_[np.zeros(m), 1.0],
            A_ub=np.c_[np.r_[x, -x], -np.ones(16)],
            b_ub=np.r_[self.y, -self.y],
            A_eq=np.r_[np.ones(m), 0.0][None, :],
            b_eq=[1.0],
        )
        self.assertAlmostEqual(z.fun, oracle.fit(self.x, self.y), places=6)

    def test_known_impossible(self):
        self.assertAlmostEqual(
            oracle.fit(np.array([[0.4, 0.4], [1.0, 1.0]]), np.array([0.1, 0.9])), 0.4
        )

    def test_contrast_chronology(self):
        self.assertEqual(
            audit.later_pairs(sources.TIMES),
            [(71.4, 85.0), (85.0, 96.0), (96.0, 106.1)],
        )
        with self.assertRaises(ValueError):
            audit.later_pairs(sources.TIMES[1:])

    def test_tie_atomicity(self):
        x = [np.array([1000, 1000]), np.array([1000])]
        a, b = audit.signed(x, [np.array([1]), np.array([7])], 4, [1.0, -1.0])
        self.assertEqual((a, b), (1.0, 0.0))

    def test_lp_separation(self):
        x = limit.cdfs([np.array([4, 6])] * 12)
        w = limit.choose(x, np.r_[np.ones(6), np.zeros(6)], np.zeros(12))
        self.assertAlmostEqual(w[:6].sum(), 1.0)
        self.assertLessEqual(abs(w).max(), 0.200001)
        self.assertAlmostEqual(w.sum(), 0)

    def test_nonoverlap(self):
        a, b = limit.split(np.arange(51), self.rng)
        self.assertEqual(len(set(a) | set(b)), 51)
        self.assertFalse(set(a) & set(b))

    def test_pin(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p / sources.FIG[0]).write_bytes(b"bad workbook")
            with self.assertRaises(ValueError):
                sources.figure(p, False)

    def test_read_split_signs(self):
        r = json.loads((evaluate.ROOT / "limit.json").read_text())
        for key in ["far", "donors"]:
            self.assertGreater(min(r[key]["repeat_lower"]), 0)
        self.assertLess(max(r["repeat"]["repeat_lower"]), 0)
        self.assertLess(min(r["near"]["repeat_lower"]), 0)

    def test_no_forecast_claim(self):
        d = json.loads((evaluate.ROOT / "results.json").read_text())
        self.assertFalse(any(b["passed"] for b in d.values()))
        a = json.loads((evaluate.ROOT / "audit.json").read_text())
        self.assertLess(max(z["gap"] for z in a["times"]), 0)
        self.assertEqual(sum(z["gap"] > 0 for z in a["donors"]), 3)

    def test_chart(self):
        s = demo.render()
        self.assertNotIn("%%", s)
        self.assertEqual(s, (evaluate.ROOT / "demo.html").read_text())
        oracle_data = json.loads((evaluate.ROOT / "oracle.json").read_text())
        for key in ("far", "repeat"):
            self.assertIn(f"{100 * oracle_data[key][0]:.2f}", s)
