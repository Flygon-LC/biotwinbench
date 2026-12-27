"""Only synthetic participants and published aggregates. No downloaded files needed."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import expit

from biotwinbench.simulators import telomere_cardiorenal as sim
from studies.telomere.cardiorenal import analysis, challenge, graz, sources, view


class TestForecast(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(220)
        n = 180
        x = np.exp(rng.normal(size=(n, 22)))
        x[:, 0] = rng.integers(40, 80, n)
        x[:, 1] = rng.integers(2, size=n)
        x[:, 2] = rng.uniform(20, 30, n)
        self.x = x
        self.y = rng.integers(2, size=n)
        self.w = rng.uniform(0.1, 2, n)
        self.units = np.array([[i // 2 % 6, i % 2] for i in range(n)])

    def test_minimum_and_weights(self):
        z = sim.Mapping.fit(self.x, self.w, "joint").transform(self.x)
        b = sim.solve(z, self.y, self.w, 0.02)
        grad = self.w * (expit(z @ b[1:] + b[0]) - self.y) / sum(self.w)
        self.assertAlmostEqual(grad.sum(), 0)
        np.testing.assert_allclose(z.T @ grad, -0.02 * b[1:], atol=1e-9)
        np.testing.assert_allclose(b, sim.solve(z, self.y, self.w * 42, 0.02))
        with self.assertRaises(ValueError):
            sim.solve(z, np.ones(len(z)), self.w, 0.02)

    def test_control_excludes_marker(self):
        m = sim.Mapping.fit(self.x, self.w, "cystatin")
        bad = self.x.copy()
        bad[:, 18:] = np.nan
        np.testing.assert_array_equal(m.transform(self.x), m.transform(bad))
        with self.assertRaises(ValueError):
            sim.select(bad, "joint")
        bad[:, 17] = np.nan
        np.testing.assert_allclose(
            sim.select(bad, "routine"), sim.select(self.x, "routine")
        )

    def test_no_test_normalization(self):
        def predict(x):
            return sim.forecast(self.x, self.y, self.w, x, "linked_ts", 0.02)

        changed = self.x.copy()
        changed[1:, 17:] *= 30
        np.testing.assert_allclose(predict(self.x)[0], predict(changed)[0], atol=1e-12)
        np.testing.assert_allclose(
            predict(self.x[:1])[0], predict(self.x)[0], atol=1e-12
        )

    def test_augmented_blocks(self):
        x = np.column_stack([self.x, np.ones((len(self.x), 8))])
        for name in ("routine", "joint", "linked", "joint_ts", "linked_ts"):
            dim = sim.Mapping.fit(self.x, self.w, name).mean.size
            self.assertEqual(sim.Mapping.fit(x, self.w, name).mean.size, dim + 21)

    def test_survival_projection(self):
        a = np.random.default_rng(88).random((100, 3))
        ref = np.array([isotonic_regression(v).x for v in a])
        np.testing.assert_allclose(sim.survival(a), 1 - ref)
        with self.assertRaises(ValueError):
            sim.survival(-a)

    def test_psu(self):
        groups = sim.folds(self.units)
        weights = sim.resample(self.units, 50, np.random.default_rng(1))
        for j in range(12):
            np.testing.assert_array_equal(weights[:, j], weights[:, j + 12])
            self.assertEqual(groups[j], groups[j + 12])
        np.testing.assert_allclose(weights.sum(1), len(groups))
        self.assertEqual(len(np.unique(groups)), 5)

    def test_permutation(self):
        idx = analysis.shuffle(self.x, np.random.default_rng(217))
        np.testing.assert_array_equal(np.sort(idx), np.arange(len(idx)))
        np.testing.assert_array_equal(self.x[idx, 0] // 5, self.x[:, 0] // 5)
        np.testing.assert_array_equal(self.x[idx, 1], self.x[:, 1])
        self.assertGreater((idx != np.arange(len(idx))).sum(), 40)

    def test_aucs(self):
        s = np.array([7, 3, 3, 1, 4])
        a = (s[:2, None] > s[None, 2:]) + 0.5 * (s[:2, None] == s[None, 2:])
        self.assertAlmostEqual(graz.auc(s, 2), a.mean())
        v = np.array([1.0, 0.6, 3, 1, 1])
        self.assertAlmostEqual(
            graz.weighted_auc(s, np.array([1, 1, 0, 0, 0]), v),
            np.average(a, weights=v[:2, None] * v[None, 2:]),
        )

    def test_cause_keeps_competing_events(self):
        p = sources.Panel(
            self.x,
            np.ones((3, 3)),
            self.units,
            self.w,
            3,
            np.array(["001", "002", "010"]),
        )
        q = challenge.cause_panels([p], "001")[0]
        np.testing.assert_array_equal(q.y[:, 1], [1, 0, 0])

    def test_private_cache(self):
        with TemporaryDirectory() as directory:
            f = Path(directory) / "p"
            f.write_bytes(b"test")
            files = {"p": ("", sha256(b"test").hexdigest())}
            sources.verify(directory, files=files)
            f.write_bytes(b"other")
            with self.assertRaises(ValueError):
                sources.verify(directory, files=files)
            f.unlink()
            f.symlink_to(__file__)
            with self.assertRaises(ValueError):
                sources.verify(directory, files=files)

    def test_summary(self):
        view.check()
        d = json.loads((view.HERE / "results.json").read_text())
        self.assertEqual([q["n"] for q in d["panel"].values()], [1955, 2200, 2292])
        for k, v in d["main"]["flexible"].items():
            self.assertEqual("joint_ts" in v["models"], k == "2001")
            self.assertGreater(v["contrasts"]["joint_vs_routine"]["ci"][0], 0)
            self.assertLess(v["contrasts"]["linked_vs_joint"]["gain"], 0)
            for name, row in v["contrasts"].items():
                a, b = name.split("_vs_")
                self.assertAlmostEqual(
                    row["gain"], v["models"][b]["mse"] - v["models"][a]["mse"]
                )
        self.assertLess(
            d["main"]["flexible"]["2001"]["contrasts"]["joint_ts_vs_joint"]["ci"][0], 0
        )
