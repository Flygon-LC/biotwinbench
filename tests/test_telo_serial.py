"""Check the three-table model against direct, observation-level regressions."""

import json
import unittest
from itertools import combinations

import numpy as np

from biotwinbench.simulators.telomere_serial import (
    best_symmetric,
    fit_network,
    loss,
    outcome_loss,
    reconstruct,
    scales,
    step_matrix,
    three_tables,
    update,
)
from studies.telomere.serial.demo import render
from studies.telomere.serial.evaluate import empirical, operators
from studies.telomere.serial.region import NETS, moments, residualize
from studies.telomere.serial.sensitivity import rounding
from studies.telomere.serial.sources import HERE


def direct(x, d, edges, penalty):
    n, p = x.shape
    features = []
    for j, k in [(i, i) for i in range(p)] + list(edges):
        col = np.zeros((p, p))
        col[j, k] = col[k, j] = 1
        features.append(col)
    stacked = np.stack([(x @ c.T).flatten() for c in features], axis=1)
    prior = np.diag([np.sqrt(n * penalty * (c * c).sum()) for c in features])
    w = np.linalg.lstsq(
        np.vstack([stacked, prior]),
        np.r_[d.flatten(), np.zeros(len(features))],
        rcond=None,
    )[0]
    return sum(v * c for v, c in zip(w, features, strict=True))


class Serial(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(54)
        self.x = x = rng.normal(1, 2, (125, 4))
        self.d = d = (
            rng.normal(-0.3, 1, x.shape) + 0.5 * np.roll(x, 1, axis=1) - 0.28 * x
        )
        self.m = moments(x, d)

    def test_direct_fit(self):
        for edges in [[], [(0, 3)], list(combinations(range(4), 2))]:
            for lam in [0.0, 0.01, 10.0]:
                A = fit_network(self.m, edges, lam)
                np.testing.assert_allclose(
                    A, direct(self.x, self.d, edges, lam), atol=1e-11
                )
                errors = (update(self.x, A) - self.x - self.d) ** 2
                self.assertAlmostEqual(errors.mean(), loss(self.m, A))
                for j in range(4):
                    extra = np.delete(self.x.T @ self.d[:, j] / len(self.x), j)
                    self.assertAlmostEqual(
                        errors[:, j].mean(), outcome_loss(self.m, A, j, extra)
                    )
        np.testing.assert_allclose(
            best_symmetric(self.m), direct(self.x, self.d, edges, 0.0), atol=1e-11
        )

    def test_recover_and_round(self):
        x, d = self.x, self.d
        y = x + d

        def corr(a, b):
            return np.diag(np.corrcoef(a.T, b.T)[:4, 4:])

        tables = [np.corrcoef(z.T) for z in (x, y, d)] + [corr(x, d), corr(x, y)]
        m = reconstruct(*tables)
        np.testing.assert_allclose(m, empirical(x, y)[2], atol=1e-11)
        limits = rounding(tables, 0.17)
        fits = operators(m, 0.17)
        for a, b in [("T", "own"), ("all", "own"), ("T", "all")]:
            gain = 100 * (
                1
                - loss(m, fits[a + "_refit"])
                / loss(m, fits["own" if b == "own" else "all_refit"])
            )
            lo, hi = limits[a + "_" + b]
            self.assertTrue(lo <= gain <= hi)

    def test_unknown_direction(self):
        R, D, Z = self.m
        a = step_matrix(4, (0, 1, 3), 0.35)
        c = self.x.T @ self.d / len(self.x)
        for directional in [c, c.T]:
            self.assertAlmostEqual(
                loss(self.m, a),
                (np.trace(D) + np.sum(a * (a @ R - 2 * directional))) / 4,
            )
        self.assertNotAlmostEqual(
            outcome_loss(self.m, a, 0, c[1:, 0]), outcome_loss(self.m, a, 0, c[0, 1:])
        )
        a[1, 0] = 0.0
        with self.assertRaises(ValueError):
            loss((R, D, Z), a)

    def test_errors(self):
        for edges in [[(1, 1)], [(0, 4)], [(0, 1), (0, 1)], [(2, 0)]]:
            with self.assertRaises(ValueError):
                fit_network(self.m, edges, 0.1)
        with self.assertRaises(ValueError):
            scales(0.9, -0.9)
        with self.assertRaises(ValueError):
            step_matrix(4, (1, 1), 0.5)
        with self.assertRaises(ValueError):
            three_tables(np.eye(4), np.eye(4), np.eye(3))
        with self.assertRaises(ValueError):
            outcome_loss(self.m, np.eye(4), 2, [0, 1])

    def test_fit_cannot_see_test_outcome(self):
        z = np.column_stack([np.ones(125), np.arange(125)])
        tr, te = np.arange(75), np.arange(75, 125)
        a, b = residualize((self.x, self.d, z), tr, te)
        self.d[te] += 5000
        u, v = residualize((self.x, self.d, z), tr, te)
        np.testing.assert_array_equal(u, a)
        np.testing.assert_array_equal(b[0], v[0])
        self.assertFalse(np.allclose(b[1], v[1]))

    def test_table_release(self):
        source = json.loads((HERE / "tables.json").read_text())
        archive = json.loads((HERE / "region.json").read_text())
        train, test = [
            three_tables(
                *(np.array(source[s][k]) for k in ("start", "later", "change"))
            )
            for s in ("train", "test")
        ]
        self.assertEqual(source["channels"], archive["scales"])
        for key, edges in NETS.items():
            self.assertEqual(list(map(tuple, source["presets"][key])), edges)
            a = fit_network(train, edges, source["penalty"])
            self.assertAlmostEqual(
                loss(test, a), archive["group_mse"][key]["joint"], places=6
            )
            self.assertAlmostEqual(
                outcome_loss(test, a, 0, source["test"]["other_start_ts_change"]),
                archive["group_mse"][key]["ts"],
                places=6,
            )
        self.assertFalse(archive["passed"])
        self.assertEqual(render(), (HERE / "demo.html").read_text())
