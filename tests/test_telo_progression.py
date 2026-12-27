"""Check time order, isolation, source matching and published evidence."""

import json
import unittest

import numpy as np

from biotwinbench.simulators import telomere_progression as sim
from studies.telomere.progression import (
    assay,
    bridge,
    followup,
    sources,
)
from studies.telomere.progression import evaluate as ev


class Tests(unittest.TestCase):
    def test_fold_exclusion(self):
        sites = np.repeat(np.arange(11), np.arange(1, 12))
        a = sim.folds(sites)
        for s in np.unique(sites):
            self.assertEqual(len(np.unique(a[sites == s])), 1)
        np.testing.assert_array_equal(a[::-1], sim.folds(sites[::-1]))
        with self.assertRaises(ValueError):
            sim.folds(np.array([1, 1, 2]))

    def test_scale(self):
        x = np.array([[1, 1, 2, 4]], float).T
        np.testing.assert_allclose(
            sim.calibrated(x, x)[:, 0], [-0.25, -0.25, 0.125, 0.375]
        )
        np.testing.assert_allclose(
            sim.calibrated(x, np.array([[0], [100]]))[:, 0], [-0.5, 0.5]
        )
        with self.assertRaises(ValueError):
            sim.calibrated(x, x * np.nan)

    def test_clinical(self):
        self.assertEqual(
            [
                sources.stage(k)
                for k in ["Stage IVB", "Stage I", "Stage X", "Stage IIA", "IV"]
            ],
            [4, 1, None, 2, None],
        )
        s = "TCGA-XX-0001-01A-11R-0000-00"
        self.assertIn(s, sources.extract([(s, 5)], 0, [1]))
        self.assertFalse(sources.extract([(s, 5), (s, 3)], 0, [1]))
        self.assertFalse(sources.extract([(s.replace("01A", "06A"), 5)], 0, [1]))

    def test_timing(self):
        a = np.zeros((5, 17))
        a[:, 13:15] = [[1, 365], [1, 366], [0, 1094], [0, 1095], [1, 1096]]
        keep, y = ev.eligible(a)
        np.testing.assert_array_equal(keep, [0, 1, 0, 1, 1])
        np.testing.assert_array_equal(y[keep], [1, 0, 0])

    def test_delayed(self):
        group = np.array(list("aaaaab"))
        start = np.array([10, 15, 20, 30, 0, 0])
        stop = np.array([20, 20, 35, 45, 20, 30])
        status = np.array([1, 0, 1, 1, 1, 1])
        ids, mask = sim.risk_sets(group, start, stop, status, 35)
        np.testing.assert_array_equal(ids, [0, 2, 4])
        np.testing.assert_array_equal(mask[0], [1, 1, 0, 0, 1, 0])
        np.testing.assert_array_equal(mask[1], [0, 0, 1, 1, 0, 0])
        np.testing.assert_allclose(
            followup.score_events(np.zeros(6), ids, mask), 0, atol=1.0e-12
        )
        with self.assertRaises(ValueError):
            sim.risk_sets(group, stop, stop, status, 35)

    def test_partial_fit(self):
        n = 42
        d = np.arange(n, dtype=float)
        cases, mask = sim.risk_sets(np.ones(n), np.zeros(n), 1 + d, np.ones(n), n)
        x = np.c_[d, np.sin(d)]
        b = sim.fit_risk(x, cases, mask, 0.03)
        self.assertLess(b[0], 0)
        z = (x - x.mean(0)) / x.std(0)
        from scipy.special import softmax

        probs = softmax(np.where(mask, x @ b, -np.inf), axis=1)
        grad = (probs @ z - z[cases]).mean(axis=0) + 0.03 * b * x.std(0)
        np.testing.assert_allclose(grad, 0, atol=1e-5)

    def test_calibration(self):
        a = np.arange(30.0).reshape(10, 3)
        a[:, 0] *= -1
        w = sim.enzyme_weights([a])
        self.assertEqual(w[0], 0)
        self.assertGreater(w[1], 0)
        self.assertEqual(sim.enzyme_weights([a], (0,)).sum(), 0)
        with self.assertRaises(ValueError):
            sim.enzyme_weights([a], (2,))

    def test_held_out(self):
        rng = np.random.default_rng(35)
        n = 80
        c = np.array(["a", "b"] * 40)
        s = np.repeat(np.arange(20), 4)
        a = rng.normal(size=(n, 13))
        a[:, 0] = np.arange(n) % 4 + 1
        y = rng.integers(2, size=n)

        def pred(z):
            return ev.predict((s, c, a, z), ev.PRIMARY, penalty=None)[0]["linked"]

        first = pred(y)
        test = sim.folds(s) == 0
        y[test] = 1 - y[test]
        np.testing.assert_allclose(first[test], pred(y)[test])
        ref = sim.design(c, a, np.flatnonzero(~test))["control"]
        a[test, 4:] += 1.0e3
        np.testing.assert_array_equal(
            ref[~test], sim.design(c, a, np.flatnonzero(~test))["control"][~test]
        )

    def test_control_matching(self):
        rng = np.random.default_rng(340)
        names = ["TERT"] + [f"gene{i}" for i in range(350)]
        a, b = bridge.match(
            names,
            rng.normal(size=(30, len(names))),
            rng.random(30),
            rng.random(30),
            rng,
        )
        self.assertTrue(np.all(a != b))
        self.assertGreater(min(a.min(), b.min()), 0)
        self.assertEqual(len(set(b)), 250)

    def test_record(self):
        from hashlib import sha256

        for file, h in {
            **assay.PLANS,
            "PLAN.md": ev.PLAN,
            "MATRIX.md": bridge.PLAN,
            "FOLLOWUP.md": followup.PLAN,
        }.items():
            self.assertEqual(sha256((ev.HERE / file).read_bytes()).hexdigest(), h)
        for name in ("results", "bridge", "followup"):
            saved = json.loads((ev.HERE / (name + ".json")).read_text())
            self.assertNotIn("TCGA-", str(saved))
            self.assertLessEqual(saved["main"]["n"], saved["counts"]["timely"])
