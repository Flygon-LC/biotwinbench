"""Test rank transfer and validate separation of training and held-out outcomes."""

import json
import unittest

import numpy as np

from biotwinbench.simulators.telomere_endmap import (
    center,
    end_forecasts,
    percentiles,
    predict,
    shortest,
    specificity,
    training_design,
)
from studies.telomere.endmap.demo import build
from studies.telomere.endmap.depth import ranking, thin
from studies.telomere.endmap.paired import summary
from studies.telomere.endmap.robust import ols
from studies.telomere.endmap.sources import HERE


class EndMap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.x, self.d, self.y = rng.normal(size=(3, 6, 12))
        self.template = rng.normal(size=12)
        self.ends = np.array([0, 1, 4, 6, 8, 9, 10, 11])
        self.anatomy = rng.normal(size=(12, 3))
        self.maps = rng.normal(size=(12, 2))
        self.ids = np.arange(12)

    def test_held_out_pair(self):
        y = center(self.y[:, self.ends])
        p = predict(self.x, self.d, self.template, self.ends, y, 2)
        y[2] = np.nan
        q = predict(self.x, self.d, self.template, self.ends, y, 2)
        for k, v in p.items():
            np.testing.assert_equal(v, q[k])
            self.assertAlmostEqual(v.mean(), 0.0)

    def test_arm_pairing(self):
        tr = np.array([0, 1, 3, 4, 5])
        _, values = training_design(
            self.x, self.d, self.template, self.ends, tr, 2, True, False
        )
        self.x[2, 4] += 1
        _, changed = training_design(
            self.x, self.d, self.template, self.ends, tr, 2, True, False
        )
        # No 5 in the eight-arm panel so changing 4 can only change the matched column.
        self.assertEqual(
            np.flatnonzero(np.any(values != changed, axis=0)).tolist(), [5]
        )
        with self.assertRaises(ValueError):
            predict(self.x, self.d, self.template, self.ends, self.y, 2)

    def test_held_out_chromosome(self):
        y = self.y[0].copy()
        a, p = end_forecasts(self.anatomy, self.maps, y, self.ids)
        y[:2] = [-1000, 1000]
        b, q = end_forecasts(self.anatomy, self.maps, y, self.ids)
        for k, v in p.items():
            np.testing.assert_allclose(v[:2], q[k][:2])
        self.assertFalse(np.array_equal(a[:2], b[:2]))
        self.assertEqual(b[:2].tolist(), [0.0, 1.0])

    def test_second_solver(self):
        y = self.y[0]
        _, p = end_forecasts(self.anatomy, self.maps, y, self.ids)
        np.testing.assert_allclose(
            p["anatomy"], ols(self.anatomy, y, self.ids // 2), atol=1e-10
        )
        _, q = end_forecasts(self.anatomy, np.exp(self.maps), np.exp(y), self.ids)
        for k, v in p.items():
            np.testing.assert_allclose(v, q[k])

    def test_ties(self):
        a = np.array([1, 2, 2, 5, 6, 9])
        np.testing.assert_allclose(shortest(a), [1, 0.5, 0.5, 0, 0, 0])
        np.testing.assert_allclose(ranking(np.stack([a, a]))[1], percentiles(a, a))
        self.assertEqual(
            percentiles(a, np.array([-1, 2, 10])).tolist(), [0.0, 1 / 3, 1.0]
        )
        self.assertAlmostEqual(shortest(np.ones(38)).sum(), 12.0)

    def test_shuffle(self):
        s = specificity(self.x, self.x)
        self.assertAlmostEqual(s["donor_p"], 1 / 720)
        self.assertAlmostEqual(s["correlation"], 1)
        self.assertEqual(s["arm_p"], 0.0002)
        with self.assertRaises(ValueError):
            specificity(np.ones_like(self.x), self.x)
        z = summary(np.tile([0.5, 0.1, 0.6, 22], (6, 1)))
        self.assertEqual(z["swap_p"], 2 / 64)

    def test_same_depth(self):
        x = np.arange(31)
        z = thin(x, np.random.default_rng(1), 200)
        self.assertEqual(z.shape, (200, 20))
        self.assertTrue(all(len(np.unique(r)) == 20 for r in z))
        with self.assertRaises(ValueError):
            thin(x[:19], np.random.default_rng(1))
        np.testing.assert_array_equal(z, thin(x, np.random.default_rng(1), 200))

    def test_results(self):
        def load(file):
            return json.loads((HERE / file).read_text())

        self.assertFalse(load("results.json")["main"]["passed"])
        archive = load("transfer.json")
        self.assertFalse(archive["passed"])
        self.assertEqual(
            [k for k, v in archive["results"].items() if v["passed"]],
            ["blood", "fibroblast", "fibroblast_ten"],
        )
        x = load("paired.json")["checks"]["main"]
        d = load("depth.json")
        for k in ("fibroblast", "ipsc", "gap", "wins", "swap_p"):
            self.assertEqual(x[k], d["mean_full"][k])
        self.assertEqual(d["matched_ends"], 163)
        for k, v in archive["results"].items():
            table = np.array([r[1:] for r in v["display"]])
            for j, name in [(0, "fixed"), (2, "anatomy")]:
                self.assertAlmostEqual(
                    np.mean((table[:, j] - table[:, 1]) ** 2), v["mse"][name], places=6
                )
        self.assertEqual(build(), (HERE / "demo.html").read_text())


class ExternalPanel(unittest.TestCase):
    def test_reference_ties(self):
        from biotwinbench.simulators.telomere_endmap import consensus
        from studies.telomere.endmap.replicate import ranks

        for n in range(20, 39):
            ascending = np.arange(n)
            m = np.stack(
                [percentiles(ascending, z) for z in (ascending, ascending[::-1])],
                axis=1,
            )
            np.testing.assert_equal(consensus(m), 0.5)
            self.assertEqual(ranks(list(consensus(m))), [0.5 * n] * n)

    def test_reordered_panel(self):
        from studies.telomere.endmap.replicate import example, score

        data = example()
        a = score(data)
        data["arms"].reverse()
        for row in data["pairs"]:
            for cells in row.values():
                cells.reverse()
        b = score(data)
        self.assertAlmostEqual(a["mean_gap"], b["mean_gap"])
        self.assertEqual(a["positive"], b["positive"])
        self.assertEqual(a["included"], 12)

    def test_exclusions(self):
        from studies.telomere.endmap.replicate import example, score, unique

        data = example()
        for row in data["pairs"][:6]:
            row["ipsc"][:19] = [None] * 19
        self.assertEqual(score(data)["excluded"], 6)
        data["pairs"][6]["fibroblast"][:20] = [[100, 19]] * 20
        with self.assertRaises(ValueError):
            score(data)
        with self.assertRaises(ValueError):
            unique([("a", 1), ("a", 2)])
        data = example()
        data["pairs"][0]["id"] = 3
        with self.assertRaises(ValueError):
            score(data)
        data = example()
        data["pairs"][0]["ipsc"][0][0] = float("inf")
        with self.assertRaises(ValueError):
            score(data)
