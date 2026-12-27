"""Synthetic checks and archived aggregate consistency for the reserve test."""

import json
import unittest
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_reserve as model
from studies.telomere.reserve import checks, replay


def sample():
    rows = []
    for j, key in enumerate([0, 0, 1, 2, 3]):
        prefix = model.Prefix(21 + j, j % 2, 3, (0, 1, 1 + j), (5, 3, 2 + j))
        future = np.arange(1, j + 3) * 15
        rows.append((key, prefix, future + 5, 3 + future * (0.2 + j / 40)))
    return model.Panel.build(rows)


class TestReserve(unittest.TestCase):
    def test_frozen_prefix(self):
        p = model.Prefix(42, 0, 4, (5, 2, 1), (10, 6, 4))
        x = p.design([20, 25])
        np.testing.assert_allclose(x[0], [10, 0.8, 8, 5, 10, 6, 4, 42, 0, np.log(2)])
        np.testing.assert_allclose(x[1], p.design([25])[0])
        for days in ([10], [20, 19], [15, 15], [np.nan]):
            with self.assertRaises(ValueError):
                p.design(days)

    def test_donor_weights(self):
        p = sample()
        np.testing.assert_allclose(np.bincount(p.donor, p.w), 0.25)
        np.testing.assert_allclose(
            np.bincount(p.series, p.w), [0.125, 0.125, 0.25, 0.25, 0.25]
        )
        for train, test, _ in p.folds():
            self.assertFalse(set(train.donor) & set(test.donor))
            self.assertAlmostEqual(train.w.sum(), 1)
        for pos in ("first", "last", "all"):
            np.testing.assert_allclose(
                replay.by_donor(p, p.series, pos), [0.5, 2, 3, 4]
            )

    def test_grid_matches_direct_search(self):
        d = sample()
        plain, linked = model.calibrate(d)
        z, _ = model.scale(d.x[:, -1], d.x[:, -1], d.w)

        def mse(t):
            b, c, g = t
            r = c * np.exp(b * z)
            pred = r * (1 - np.exp(-g * d.x[:, 2] / r))
            return np.average((pred - d.y) ** 2, weights=d.w)

        self.assertEqual(plain, min([t for t in model.GRID if t[0] == 0], key=mse))
        self.assertEqual(linked, min(model.GRID, key=mse))

    def test_target_assay_units_cancel_in_transfer(self):
        d = sample()
        changed = d.x.copy()
        changed[:, -1] += np.log(1000)
        p, _ = model.predict(d, d.x, d.w)
        q, _ = model.predict(d, changed, d.w)
        for k in p:
            np.testing.assert_allclose(p[k], q[k], atol=1e-10)

    def test_nested_holdout_and_no_assay_controls(self):
        d = sample()
        tr, te, _ = next(d.folds())
        p, _ = model.predict(tr, te.x)
        te.y[:] = 9999
        te.x[:, -1] = 0
        q, _ = model.predict(tr, te.x)
        for k in ("capacity", "rescaled", "linear", "quadratic"):
            np.testing.assert_allclose(p[k], q[k])
        np.testing.assert_allclose(
            q["capacity"], model.capacity(te.x[:, 2], 0, model.calibrate(tr)[0])
        )

    def test_aggregate_checks(self):
        d = json.loads((replay.HERE / "results.json").read_text())
        self.assertFalse(d["passes"])
        self.assertEqual(
            sha256((replay.HERE / "PLAN.md").read_bytes()).hexdigest(), d["plan"]
        )
        self.assertEqual(
            sha256((replay.HERE / "CHECKS.md").read_bytes()).hexdigest(), checks.CHECKS
        )
        for name, t in d["tests"].items():
            scores = t["scores"]["all"]
            for key, comp in t["reserve_vs"].items():
                self.assertAlmostEqual(
                    comp["mse_gain_pct"],
                    100 * (1 - scores["reserve"]["mse"] / scores[key]["mse"]),
                    places=4,
                )
            if name in d["coverage"]:
                self.assertEqual(
                    d["exploratory"][name]["local"]["linked_mse"],
                    scores["reserve"]["mse"],
                )
        self.assertLess(d["exploratory"]["sturm"]["initial_count"]["gain_pct"], 0)
        self.assertLess(d["exploratory"]["lee"]["age"]["gain_pct"], 0)
