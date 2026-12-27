"""Checks on synthetic inputs only. No chart downloads."""

import itertools
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_turnover as model
from studies.telomere.turnover import biegler, changes, diagnostics, replay, sources


def literal(x, y, g, w, lam):
    """Explicitly repeat rows and solve the normal equations separately."""
    errors = []
    for i in range(len(y)):
        which = np.repeat(np.arange(len(g)), (g != g[i]) * w)
        m = x[which].mean(0)
        sd = x[which].std(0)
        sd[sd < 1e-12] = 1
        z = (x[which] - m) / sd
        target = y[which]
        beta = np.linalg.lstsq(
            np.vstack([z, np.eye(x.shape[1]) * np.sqrt(lam)]),
            np.r_[target - target.mean(), np.zeros(x.shape[1])],
            rcond=None,
        )[0]
        errors.append(y[i] - target.mean() - ((x[i] - m) / sd) @ beta)
    return np.array(errors)


def rms(v):
    return np.sqrt(np.mean(v**2))


class TurnoverTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(18493)

    def test_assignment_enumeration(self):
        a = np.array([2, 0, 1, 3.5])
        b = np.array([0, 1, 2, 2.5, 3, 4])
        ix, blocks = model.assignments(a, b, 0.5)
        expected = {
            v
            for v in itertools.permutations(range(len(b)), len(a))
            if max(abs(a - b[list(v)])) <= 0.5
        }
        self.assertEqual(set(map(tuple, ix)), expected)
        self.assertEqual(len(set(blocks)), 4)
        _, blocks = model.assignments(a, b, 1)
        self.assertEqual(len(set(blocks)), 1)

    def test_reject_incompatible(self):
        for a, b, t in [([1, 1], [1, 2], 0), ([1], [np.nan], 1), ([1], [1], -0.5)]:
            with self.assertRaises(ValueError):
                model.assignments(a, b, t)
        with self.assertRaises(ValueError):
            model.assignments([1, 2], [1, 2], 2, limit=1)

    def test_assignment_objective(self):
        x = self.rng.random(5)
        g = self.rng.normal(size=5)
        y = self.rng.normal(size=(7, 2))
        y[:, 0] = self.rng.random(7)
        expected = [
            100 * (1 - rms(y[list(k), 1] - g) / rms(y[list(k), 1]))
            for k in itertools.permutations(range(7), 5)
            if max(abs(y[list(k), 0] - x)) <= 0.72
        ]
        np.testing.assert_allclose(
            changes._extremes(x, g, y, 0.72), model.span(expected)
        )

    def test_cluster_bootstrap(self):
        g = np.repeat(np.arange(5), 2)
        w = model.resamples(g, 400, self.rng, 3)
        np.testing.assert_array_equal(w[:, ::2], w[:, 1::2])
        self.assertTrue(((w > 0).sum(1) >= 6).all())
        self.assertTrue((w.sum(1) == len(g)).all())

    def test_fold_refit(self):
        groups = np.repeat(np.arange(6), 2)
        x = self.rng.normal(size=(12, 4))
        x[:, 1] = 1
        y = self.rng.normal(size=12)
        w = model.resamples(groups, 6, self.rng, 4)
        for lam in [0, 1, 3]:
            mat = model.projection(x, groups, w, lam)
            self.assertTrue((mat[:, groups[:, None] == groups] == 0).all())
            for k in range(len(w)):
                np.testing.assert_allclose(
                    y - mat[k] @ y, literal(x, y, groups, w[k], lam), atol=1e-9
                )
        with self.assertRaises(ValueError):
            model.projection(x, np.zeros(12), w)

    def test_no_future_peer_use(self):
        g = np.repeat(np.arange(4), 2)
        data = self.rng.normal(size=(8, 4))
        a = model.time_scores(data, g, np.ones((1, 8)))
        data[:, 3] += self.rng.normal(size=8) * 50
        b = model.time_scores(data, g, np.ones((1, 8)))
        for name in ("own", "paired", "repeat", "drift"):
            np.testing.assert_allclose(a[name], b[name])
        self.assertGreater(b["shared"].item(), a["shared"].item())

    def test_surgery_against_lstsq(self):
        n = 12
        x = np.linspace(37, 70, n)
        y = self.rng.normal(size=n)
        g = self.rng.normal(size=n)
        w = np.ones(n, int)
        groups = np.arange(n)
        results = model.rolles_scores(x, y[:, None], g, groups, w[None], True)
        for k, z, b in [
            ("shared", np.c_[x, x * x], y - g),
            ("learned", np.c_[x, x * x, g], y),
            ("half", np.c_[x, x * x], y - 0.5 * g),
            ("quadratic", np.c_[x, x * x], y),
        ]:
            self.assertAlmostEqual(results[k].item(), rms(literal(z, b, groups, w, 0)))

    def test_biegler_baseline_and_conditional_maps(self):
        n = 11
        a, b = self.rng.normal(size=(2, n, 2))
        idx = np.stack([self.rng.permutation(n) for _ in range(11)])
        pair = biegler._ridge_pair(a, b, idx)
        conditional = biegler._ridge_pair(a, b, idx, history=True)
        for k, permutation in enumerate(idx):
            left, right = a, b[permutation]
            for i, (target, peer) in enumerate([(left, right), (right, left)]):
                x = np.c_[target[:, 1], peer[:, 1]]

                def err(inputs, y):
                    return rms(literal(inputs, y, np.arange(n), np.ones(n, int), 1.0))

                self.assertAlmostEqual(pair[i][k], err(x, target[:, 0]))
                self.assertAlmostEqual(
                    biegler._controls(*target.T)["own"], err(x[:, :1], target[:, 0])
                )
                later = target.sum(1)
                base = err(x, later)
                self.assertAlmostEqual(
                    conditional[i, k], model.gain(err(x, later - peer[:, 0]), base)
                )
                self.assertAlmostEqual(
                    conditional[i + 2, k],
                    model.gain(err(np.c_[x, peer[:, 0]], later), base),
                )

    def test_variance_bound(self):
        f = diagnostics.variance_floor()
        self.assertLess(f["controls"]["0.5"]["max_gain_pct"], 0)
        self.assertGreater(f["pad"]["1"]["max_gain_pct"], 0)

    def test_source_change(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            name = "test.pdf"
            files = {name: ("unused", sha256(b"ok").hexdigest())}
            (d / name).write_bytes(b"ok")
            self.assertEqual(sources.verify(folder, files=files), d.resolve())
            (d / name).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                sources.verify(folder, files=files)

    def test_decisions_and_limits(self):
        r = json.loads((replay.HERE / "results.json").read_text())
        self.assertEqual(r["plans"], replay.PLANS)
        for k, v in replay.PLANS.items():
            self.assertEqual(sha256((replay.HERE / k).read_bytes()).hexdigest(), v)
        self.assertFalse(r["families"]["screen_pass"])
        s = r["surgery"]
        self.assertFalse(s["measurement_pass"] or s["specific_pass"])
        self.assertEqual(
            [p["count"] for p in s["tolerance"].values()], [8, 16, 384, 1152, 695296]
        )
        for k in ["one_pixel", "two_pixels"]:
            d = r["stress"][k]
            self.assertFalse(d["forecast"]["cd14_minus"]["both"]["all_ge_5pct"])
            self.assertEqual(
                d["post_score_subset"]["figure6_check"][
                    "distinct_forecast_assignments"
                ],
                int(k == "two_pixels"),
            )


class CeilingTests(unittest.TestCase):
    def test_threshold(self):
        np.testing.assert_allclose(model.affine_ceiling([0, 0.0975, 1]), [0, 5, 100])
        for z in [-0.1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                model.affine_ceiling(z)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            model.check_ceiling([1, 1, 2], [1, 2, 3])
        with self.assertRaises(ValueError):
            model.check_ceiling([1, 2, 3], [4, 4, 4])

    def test_oracle_saturates_bound(self):
        rng = np.random.default_rng(871)
        for n in [5, 17, 32]:
            for _ in range(12):
                x = rng.normal(size=n)
                y = x + rng.normal(size=n)
                summary = model.check_ceiling(x, y)
                ids = np.arange(n)
                w = np.ones(n, dtype=int)
                b = (x - x.mean()) @ y / np.sum((x - x.mean()) ** 2)
                baseline = literal(x[:, None] * 0, y, ids, w, 0)
                ols = literal(x[:, None], y, ids, w, 0)
                ridge = literal(x[:, None], y, ids, w, 1)
                f = literal(x[:, None] * 0, y - b * x, ids, w, 0)
                cap = summary["ceiling_pct"]
                self.assertAlmostEqual(cap, model.gain(rms(f), rms(baseline)))
                self.assertAlmostEqual(
                    summary["ols_pct"], model.gain(rms(ols), rms(baseline))
                )
                self.assertAlmostEqual(
                    summary["ridge_pct"], model.gain(rms(ridge), rms(baseline))
                )
                self.assertLessEqual(summary["optimistic_blend_pct"], cap + 1e-9)
                for slope in [-0.7, 0, b, 1, 4]:
                    fixed = literal(x[:, None] * 0, y - slope * x, ids, w, 0)
                    for a in [0, 0.13, 0.6, 1]:
                        actual = model.gain(
                            rms(a * ols + (1 - a) * fixed), rms(baseline)
                        )
                        self.assertLessEqual(actual, cap + 1e-9)
