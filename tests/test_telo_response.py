"""Independent numerical checks for the blood response analysis."""

import itertools
import json
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_response as m


class TestStudy(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.group = np.repeat(np.arange(6), [6, 8, 13, 15, 19, 36])
        self.d = m.Studies(self.group, self.group // 3)
        self.x = self.rng.normal(size=(len(self.group), 4))
        self.y = self.x[:, 0] + self.rng.normal(size=len(self.group))

    def test_midrank(self):
        np.testing.assert_allclose(m.percentile([8, 2, 1, 2]), [0.875, 0.5, 0.125, 0.5])
        with self.assertRaises(ValueError):
            m.percentile([np.nan])
        for n in [3, 11, 30]:
            self.assertAlmostEqual(m.percentile(np.arange(n) ** 3).mean(), 0.5)

    def test_no_leakage(self):
        held = self.group < 3
        before, p = self.d.forecast(self.x, self.y)
        b = self.y.copy()
        b[held] = 1e4
        after, q = self.d.forecast(self.x, b)
        np.testing.assert_allclose(before[held], after[held])
        self.assertEqual(p["0"], q["0"])
        self.assertGreater(np.linalg.norm(before[~held] - after[~held]), 10)

    def test_refit_by_rows(self):
        x = np.c_[self.x, self.x[:, 1], np.zeros(len(self.group))]
        y = self.y
        w = self.d.resample(self.rng)

        def direct(ids, lam):
            rows = np.concatenate([np.repeat(i, w[i]) for i in ids])
            weights = np.concatenate(
                [np.full(w[i].sum(), 1 / np.sqrt(w[i].sum() * len(ids))) for i in ids]
            )
            a = x[rows] * weights[:, None]
            b = y[rows] * weights
            return np.linalg.lstsq(
                np.vstack([a, np.sqrt(lam) * np.diag(np.linalg.norm(a, axis=0))]),
                np.r_[b, np.zeros(x.shape[1])],
                rcond=None,
            )[0]

        pred, pen = self.d.forecast(x, y, w)
        for s, train in self.d.folds.items():

            def cost(lam, train=train):
                losses = []
                for k in train:
                    i = self.d.keys[k]
                    beta = direct([self.d.keys[j] for j in train if j != k], lam)
                    losses.append(np.average((y[i] - x[i] @ beta) ** 2, weights=w[i]))
                return np.mean(losses)

            opt = min(m.GRID, key=cost)
            self.assertEqual(opt, pen[str(s)])
            idx = self.group // 3 == s
            np.testing.assert_allclose(
                pred[idx], x[idx] @ direct([self.d.keys[k] for k in train], opt)
            )

    def test_centered_design(self):
        a = m.center(self.group, np.c_[self.x, np.ones(len(self.x))], True)
        self.assertTrue(np.all(a[:, -1] == 0))
        designs = m.designs(self.group, a, np.tile(a[:, :4], 2))
        self.assertEqual(designs["full"].shape[1] - designs["flexible"].shape[1], 1)
        for i in self.d.keys:
            np.testing.assert_allclose(designs["full"][i].mean(0), 0, atol=1e-10)
        np.testing.assert_allclose(designs["linked"][:, -1], designs["full"][:, -1])

    def test_weights(self):
        e = np.sqrt(self.group)
        self.assertAlmostEqual(self.d.average(self.d.losses(e)), 2.5)
        with self.assertRaises(ValueError):
            m.Studies([0, 0, 1, 2], [0, 1, 0, 1])
        with self.assertRaises(ValueError):
            self.d.forecast(self.x, self.y, np.zeros(len(e)))
        with self.assertRaises(ValueError):
            self.d.forecast(self.x, self.y * np.nan)

    def test_derangements(self):
        x = self.x[:7, 0]
        y = self.y[:7]
        w = np.arange(1, 8) / 28
        cells = [np.arange(3), np.arange(3, 7)]

        def choices(block):
            return [
                p for p in itertools.permutations(block) if np.all(np.array(p) != block)
            ]

        exact = np.mean(
            [
                w @ (y - x + x[list(a + b)]) ** 2
                for a, b in itertools.product(*map(choices, cells))
            ]
        )
        check = m.wrong_sample(y, x, cells, w, 10000, self.rng)
        self.assertAlmostEqual(check["expected_wrong"], exact)
        self.assertAlmostEqual(check["empirical"], exact, delta=0.04)
        with self.assertRaises(ValueError):
            m.wrong_sample(y, x, [np.arange(7), np.arange(3)], w, 5, self.rng)

    def test_no_self_normalization(self):
        for index in range(12):
            group = self.group[:14]

            def peer(x, group=group):
                return m.cross_half(
                    group,
                    x,
                    lambda v: (v - v.mean(0)) / v.std(0),
                    np.random.default_rng(1),
                )

            x = self.x[:14].copy()
            before = peer(x)
            x[index] = 1e6
            after = peer(x)
            np.testing.assert_allclose(before[index], after[index])
            self.assertFalse(np.allclose(before, after))

    def test_archived_results(self):
        folder = Path(__file__).resolve().parents[1] / "studies/telomere/response"
        d = json.loads((folder / "alignment.json").read_text())
        title = (folder / "demo.html").read_text()
        self.assertEqual(d["n"], 196)
        self.assertEqual(d["discovery"]["n"], 273)
        self.assertEqual(d["transfer"]["n"], 77)
        for k in ["original", "cross_half"]:
            self.assertIn(f"{d[k]['gain']:.2f}%", title)
        c = d["original"]["control"]
        f = d["original"]["fit"]
        self.assertGreater(f["within"], c["within"])
        for a in [c, f]:
            self.assertAlmostEqual(a["total"], a["between"] + a["within"])
        timings = json.loads((folder / "timing.json").read_text())
        for test in timings["surface"].values():
            self.assertEqual(test["rank"], [1, 346])
        first = json.loads((folder / "results.json").read_text())
        self.assertLess(first["region"]["GA"]["gain"]["link"], 0)
        self.assertGreater(first["region"]["CT"]["gain"]["link"], 0)

    def test_adaptive_weight_and_shuffle_identity(self):
        e = self.x[:10, 2]
        contribution = self.x[:10, 1]
        w = np.full(10, 0.1)
        blocks = [np.arange(4), np.arange(4, 10)]
        actual = m.personalization(e, contribution, blocks, w, 100, self.rng)
        control = m.wrong_sample(e, contribution, blocks, w, 100, self.rng)
        self.assertAlmostEqual(control["expected_wrong"], actual["deranged"])
        self.assertAlmostEqual(control["mean"], actual["group"])
        self.assertLessEqual(actual["oracle_mse"], actual["half"]["loss"])
        self.assertTrue(all(0 <= p <= 1 for p in actual["transferred_weights"]))
