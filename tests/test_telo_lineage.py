"""Synthetic checks for the tree simulator, masked fits and sensitivity report."""

import json
import unittest
from dataclasses import replace
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_lineage import (
    MODELS,
    choices,
    ideal_errors,
    loss,
    nuisance,
    operator,
    permutation_losses,
    root_covariance,
)
from studies.telomere.lineage import boundary, demo, evaluate, sources


class TestLineage(unittest.TestCase):
    def setUp(self):
        edges = sources.newick("(((A:1,B:1)98:1,C:2)90:2,(D:1,E:1):3,F:4);")
        lookup = sources.paths([edges])
        self.block = sources.block(
            [
                ("a", *lookup[label], [1 + i, 20 - i, 2000 + i * i * 20])
                for i, label in enumerate("ABCDEF")
            ]
        )
        self.setting = ("linked", 0.1, 0.25, 1.0)

    def test_paths(self):
        g = self.block
        self.assertAlmostEqual(g.mutation[0, 1], 0.75)
        self.assertAlmostEqual(g.topology[0, 1], 2 / 3)
        self.assertAlmostEqual(g.mutation[0, 2], 0.5)
        self.assertEqual(g.mutation[0, 4], 0)
        self.assertAlmostEqual(g.distance[0, 2], 4)
        self.assertGreater(np.linalg.eigvalsh(g.mutation).min(), 0)

    def test_invalid_tree(self):
        for text in ["(A:1,A:1);", "(A:-1,B:2);", "(A:1,B:1);(C:2,D:3);", "(A:1,B);"]:
            with self.assertRaises(ValueError):
                sources.paths([sources.newick(text)])

    def test_masked(self):
        for m in MODELS:
            w = operator(self.block, choices(m)[-1])
            np.testing.assert_array_equal(w.diagonal(), 0.0)
            np.testing.assert_allclose(w.sum(1), 1.0)
        np.testing.assert_allclose(
            operator(self.block, choices("mean")[0]), (1 - np.eye(6)) / 5
        )

    def test_direct_conditioning(self):
        g = self.block
        z = nuisance(g.x)
        k = root_covariance(g, self.setting) + self.setting[1] * (z @ z.T)
        for i in range(6):
            keep = np.arange(6) != i
            a = np.linalg.inv(k[keep][:, keep])
            mean = np.sum(a @ g.y[keep]) / a.sum()
            expected = mean + k[i, keep] @ a @ (g.y[keep] - mean)
            self.assertAlmostEqual(expected, (operator(g, self.setting) @ g.y)[i])

    def test_later_masks_every_later_outcome(self):
        g = replace(self.block, earlier=3)
        h = replace(g, y=np.r_[g.y[:3], np.array([0.0, 1.0, 2.0])])
        for m in MODELS:
            setting = choices(m)[-1]
            w = operator(g, setting)
            self.assertEqual(w.shape, (3, 3))
            np.testing.assert_allclose(w.sum(1), 1)
            np.testing.assert_array_equal(w, operator(h, setting))
            self.assertAlmostEqual(
                loss(h, setting), np.mean((h.y[3:] - w @ g.y[:3]) ** 2)
            )

    def test_permutation_equivalence(self):
        g = self.block
        orders = np.array([np.arange(6), [2, 5, 1, 3, 0, 4]])
        fast = permutation_losses(g, self.setting, orders)
        for j, q in enumerate(orders):
            order = np.argsort(q)
            other = replace(g, mutation=g.mutation[order][:, order])
            self.assertAlmostEqual(fast[j], loss(other, self.setting))

    def test_oracle(self):
        g = self.block
        for k in [np.eye(6), np.ones((6, 6))]:
            a, b = ideal_errors(k, 0.8)
            self.assertAlmostEqual(a, b)
        a, b = ideal_errors(g.mutation, 0.5)
        self.assertLess(b, a)
        cov = 0.5 * np.eye(6) + 0.5 * g.mutation
        for mode, truth in [("mean", a), ("tree", b)]:
            w = operator(g, (mode, 0, int(mode == "tree"), 1))
            error = np.eye(6) - w
            self.assertAlmostEqual(np.trace(error @ cov @ error.T) / 6, truth)

    def test_archive(self):
        here = sources.HERE
        for name, key in [("PLAN", evaluate.PLAN), ("BOUNDARY", boundary.PLAN)]:
            self.assertEqual(
                sha256((here / (name + ".md")).read_bytes()).hexdigest(), key
            )
        r = json.loads((here / "results.json").read_text())
        self.assertFalse(r["gain"])
        self.assertFalse(r["specific"])
        self.assertEqual(r["cml"]["primary"]["targets"], 810)
        self.assertEqual(r["stem"]["primary"]["targets"], 1803)
        d = json.loads((here / "boundary.json").read_text())
        for row in d["labels"].values():
            self.assertEqual(row["targets"], 810)
            self.assertEqual(row["mixed"]["n"], 3)
        self.assertEqual(demo.render(), (here / "demo.html").read_text())
