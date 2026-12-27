"""Chronology, unit, holdout and replay checks on artificial end summaries."""

import json
import unittest
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_attrition as model
from studies.telomere.attrition import (
    anchor,
    demo,
    evaluate,
    refit,
    replay,
    separation,
    shrinkage,
    sources,
)


class TestEndForecast(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(63)
        self.panel = rng.uniform(0.5, 4, (4, 12, 5))
        self.panel[:, :, 0] = 10
        self.ages = rng.random(12)
        self.child = rng.uniform(1, 3, 12)
        self.other = self.panel[:2, :, :2].copy()

    def test_slope(self):
        x = 4 - model.EARLY[:, None] * np.arange(1, 4)[None, :] * 0.01
        np.testing.assert_allclose(model.rate(x), [0.01, 0.02, 0.03])

    def test_calendar(self):
        with self.assertRaises(ValueError):
            model.predict(self.panel[:3], self.child, self.ages)
        with self.assertRaises(ValueError):
            model.refits(self.panel, self.panel[:3, :, :2])
        with self.assertRaises(ValueError):
            model.anchors(self.panel, {}, [1], self.panel[:3, :, :2])

    def test_optical_held_chromosome(self):
        a = model.predict(self.panel, self.child, self.ages, self.other[0])
        changed = self.panel.copy()
        changed[:, :2, :] *= 11
        b = model.predict(changed, self.child, self.ages, self.other[0])
        for k, v in a.items():
            np.testing.assert_allclose(b[k][:2], v[:2])

    def test_swap_prediction(self):
        a = model.predict(self.panel, self.child, self.ages)
        x = self.ages.copy()
        x[:2] = x[:2][::-1]
        b = model.predict(self.panel, self.child, x)
        for k in model.CONTROL:
            np.testing.assert_allclose(a[k + "_swap"][:2], b[k][:2])

    def test_refit_excludes_partner(self):
        x = model.refits(self.panel, self.other)
        other = self.other.copy()
        other[:, 1, 1] += 200
        y = model.refits(self.panel, other)
        for k in x:
            self.assertAlmostEqual(x[k][0], y[k][0])

    def test_centering(self):
        tr = self.panel[:, 2:, 1]
        x, y = tr[0], tr[-1]
        dt = model.EARLY[-1] - model.EARLY[0]
        slope = np.polyfit(x, (x - y) / dt, 1)[0]
        common = np.polyfit(model.EARLY, -tr.mean(1), 1)[0]
        self.assertAlmostEqual(
            model.refits(self.panel)["center"][0],
            common + slope * (self.panel[-1, 0, 1] - y.mean()),
        )

    def test_agreement(self):
        a = model.anchors(self.panel, {}, [11, 21.1])
        b = model.refits(self.panel)
        np.testing.assert_allclose(
            a["proportional_local"],
            self.panel[-1, :, 1] - np.outer([11, 21.1], b["latest"]),
        )

    def test_disjoint(self):
        x = self.panel[-1, :, 1].copy()

        def evaluate_origin():
            return model.separate(
                self.panel, x, self.child, self.ages, [1], np.ones(len(x), bool)
            )

        a = evaluate_origin()
        x[0] *= 2
        b = evaluate_origin()
        for k in ("first", "other", "linear"):
            self.assertTrue(replay.matches(a[k][0, 0], b[k][0, 0]))
        self.assertAlmostEqual(b["latest"][0, 0], a["latest"][0, 0] * 2)

    def test_noise(self):
        c = 0.2
        u = np.array([-1.0, 1.0])
        a = (1 + u - 0.4) ** 2
        b = (1 + u - c * (2 + u)) ** 2
        self.assertAlmostEqual((a - b).mean(), separation.artifact(c, u.var()))

    def test_oracle(self):
        x = np.arange(1.0, 5.0)
        self.assertEqual(shrinkage.oracle(x, x * 0.5), {"fraction": 0.5, "rmse": 0.0})
        self.assertEqual(shrinkage.oracle(x, 2 * x)["fraction"], 1.0)

    def test_paired(self):
        y = np.array([[1.0, 3.0, 4.0, 1.0], [1.0, 2.0, 3.0, 4.0]])
        q = evaluate.compare(y * 0.75, y, np.array([0, 1, 3, 7]))
        self.assertEqual(q["interval"], [0.25, 0.25])
        self.assertEqual(q["omit"], [0.25, 0.25])

    def test_index(self):
        self.assertEqual(len(sources.ARMS), 34)
        for p, q in zip(sources.ARMS[::2], sources.ARMS[1::2], strict=True):
            self.assertEqual(p[:-1] + "q", q)

    def test_plans(self):
        for m, k in [
            (evaluate, "PLAN"),
            (anchor, "ANCHOR"),
            (separation, "SEPARATION"),
            (refit, "REFIT"),
            (shrinkage, "SHRINKAGE"),
        ]:
            self.assertEqual(
                m.PLAN, sha256((sources.HERE / (k + ".md")).read_bytes()).hexdigest()
            )
        self.assertFalse(replay.matches(1, True))
        self.assertFalse(replay.matches({"x": 0.0}, {"x": 0.00001}))

    def test_results(self):
        here = sources.HERE
        self.assertEqual(demo.render(), (here / "demo.html").read_text())
        a = json.loads((here / "refit.json").read_text())
        b = json.loads((here / "shrinkage.json").read_text())
        for k in ("sequence", "optical"):
            self.assertTrue(
                replay.matches(
                    a[k]["against_shared"]["center"], b[k]["center_vs"]["1.0"]
                )
            )
        self.assertLess(b["optical"]["center_vs"]["0.5"]["interval"][1], 0)
        self.assertGreater(b["sequence"]["center_vs"]["0.5"]["interval"][0], 0)


if __name__ == "__main__":
    unittest.main()
