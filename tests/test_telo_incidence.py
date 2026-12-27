"""Check the retrospective association transfers independently of source workbooks."""

import json
import unittest
from math import log

import numpy as np

from biotwinbench.simulators.telomere_incidence import (
    block_fit,
    permuted_predictions,
    predict,
    project,
)
from studies.telomere.incidence import demo, evaluate, organs, sources, stress


class Transfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(100)
        self.x = rng.normal(size=(19, 4))
        self.x[:, 0] = 2
        self.y = rng.normal(size=19)
        self.groups = np.arange(19) % 5

    def test_solve(self):
        x, y = self.x, self.y
        z = (x - x.mean(0)) / np.where(x.std(0) == 0, 1, x.std(0))
        b = np.linalg.lstsq(
            np.vstack((z, np.eye(4) * np.sqrt(1.9))),
            np.r_[y - y.mean(), np.zeros(4)],
            rcond=None,
        )[0]
        pred, coef = project(x, y, x, 0.1)
        np.testing.assert_allclose(pred, z @ b + y.mean())
        np.testing.assert_allclose(coef, b, atol=1e-14)

    def test_test_labels_inaccessible(self):
        data = {
            "US": {i: (i * 0.1, 1, 8) for i in range(8)},
            "UK": {i: (i * 0.05, 1, i + 1) for i in range(8)},
        }

        def call():
            return predict(data, "US", "UK", range(5), [5, 6, 7])[0]

        records = call()
        data["UK"][6] = (1e9, 4, 7)
        for variant, p in call().items():
            for k, v in p.items():
                np.testing.assert_array_equal(records[variant][k], v)
        with self.assertRaises(ValueError):
            predict(data, "US", "UK", range(5), [3, 7])
        with self.assertRaises(ValueError):
            predict(data, "US", "UK", range(5), [7], "UK")

    def test_blocks(self):
        x, y, g = self.x, self.y, self.groups
        p, _ = block_fit(x[None], y[None], g)
        for k in np.unique(g):
            keep = g != k
            expected, _ = project(x[keep], y[keep], x[~keep], 0.1)
            corrupted = np.where(keep, y, 123456)
            q, _ = block_fit(x[None], corrupted[None], g, hold=k)
            np.testing.assert_allclose(p[0, ~keep], expected)
            np.testing.assert_allclose(q[0], expected)
        with self.assertRaises(ValueError):
            block_fit(x[None], y[None], g * 0)

    def test_permutation_full_refits(self):
        x, y, g = self.x, self.y, self.groups
        rng = np.random.default_rng(511)
        draws = np.tile(x[:, 1], (20, 1))
        for label in np.unique(g):
            ii = g == label
            draws[:, ii] = rng.permuted(draws[:, ii], axis=1)
        direct = permuted_predictions(x[:, 2:], y, g, draws)
        for a, row in zip(direct, draws, strict=True):
            expected, _ = block_fit(np.c_[x[:, 2:], row][None], y[None], g)
            np.testing.assert_allclose(a, expected[0], atol=1.0e-12)

    def test_resampled_refits(self):
        x, y, g = self.x, self.y, self.groups
        w = np.array([3, 0, 1, 0, 1])
        actual = stress.losses(stress.moments(x, y, g), w, 0.1)[0]
        ii = np.arange(len(g)).repeat(w[g])
        for k in range(5):
            keep = ii[g[ii] != k]
            p, _ = project(x[keep], y[keep], x[g == k], 0.1)
            self.assertAlmostEqual(np.mean((p - y[g == k]) ** 2), actual[k])

    def test_scaling_and_rank(self):
        x = np.array([1.0, 2.0, 3.0])
        got = evaluate.rank_swap(x, x, x[::-1])
        self.assertAlmostEqual(got["difference"], 2)
        self.assertEqual((got["upper"], got["total"]), (2, 8))
        np.testing.assert_allclose(
            sources.ratio("2.0 (1.0 , 3.0)"), [log(2), log(3) / 3.92]
        )
        for s in ["0.1 (0.5 , 1.0)", "1.0 (1 , 2)", "not reported"]:
            with self.assertRaises(ValueError):
                sources.ratio(s)

    def test_archived_matches(self):
        def read(name):
            return json.loads((organs.HERE / f"{name}.json").read_text())

        uk, h, checks = read("organs"), read("hospitals"), read("stress")
        self.assertTrue(uk["pass"])
        self.assertFalse(read("extension")["main"]["US to UK"]["pass"])
        self.assertEqual(len(uk["main"]["predictions"]), 62)
        self.assertEqual(checks["UK"]["main"], uk["main"]["gain"]["adjusted"])
        for site in ("Vanderbilt", "Marshfield"):
            a = h[site]
            self.assertEqual(sum(c["n"] for c in a["categories"].values()), 1006)
            self.assertAlmostEqual(a["gain"]["primary"], checks[site]["main"])
            self.assertTrue(a["pass"])
            self.assertLess(a["permutation_tail"], 0.025)
        self.assertLess(checks["UK with genetics"]["refit_interval"][0], 0)
        self.assertLess(checks["Marshfield with score"]["refit_interval"][0], 0)
        self.assertGreater(checks["Vanderbilt with score"]["refit_interval"][0], 0)
        content = demo.render()
        self.assertNotIn("%%", content)
        self.assertEqual(content, (organs.HERE / "demo.html").read_text())
