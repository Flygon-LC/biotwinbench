"""No human records or network needed for holdout guard tests."""

import json
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_holdout as model
from studies.telomere.holdout.evaluate import audit
from studies.telomere.holdout.source import heldouts


class Holdout(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.x = rng.normal(size=(9, 4))
        self.y = rng.normal(size=9)
        self.spots = np.broadcast_to(np.arange(9)[:, None, None], (9, 2, 5)).copy()
        self.test = np.zeros_like(self.spots, dtype=bool)
        self.test[:, :, 0] = True

    def test_no_label_leakage(self):
        pred = model.nested(self.x, self.y)
        for i in range(len(pred)):
            target = self.y.copy()
            target[i] += 100
            self.assertAlmostEqual(pred[i], model.nested(self.x, target)[i])

    def test_primal_refit(self):
        x, y = self.x, self.y

        def estimate(i, training, penalty):
            a, b = x[training], y[training]
            s = a.std(0)
            z = (a - a.mean(0)) / s
            w = np.linalg.solve(
                z.T @ z + penalty * len(a) * np.eye(a.shape[1]), z.T @ (b - b.mean())
            )
            return b.mean() + ((x[i] - a.mean(0)) / s) @ w

        for i, p in enumerate(model.nested(x, y)):
            train = [j for j in range(len(y)) if i != j]

            def loss(k, subset=train):
                return sum(
                    (estimate(j, [v for v in subset if v != j], k) - y[j]) ** 2
                    for j in subset
                )

            best = min([0.01, 0.1, 1.0, 10.0, 100.0], key=loss)
            self.assertAlmostEqual(p, estimate(i, train, best))

    def test_constant_and_invalid(self):
        np.testing.assert_allclose(
            model.nested(self.x * 0, self.y), model.training_mean(self.y)
        )
        self.x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.nested(self.x, self.y)

    def test_permutations(self):
        q = audit(self.spots, self.y, self.test)
        self.assertAlmostEqual(q["exact_seen"]["all_labels_floor"], 1.0)
        self.assertEqual(q["exact_new"]["hit_rate"], 0)
        self.assertAlmostEqual(q["exact_new"]["actual"]["r2"], 1 - (9 / 8) ** 2)

    def test_mixed_hits(self):
        # With one missed test spot, use the mean for half of person zero's predictions.
        self.spots[0, 0, 0] = 100
        w, rate = model.spot_weights(self.spots, self.test)
        self.assertAlmostEqual(rate, 17 / 18)
        self.assertAlmostEqual((w @ self.y)[0], (self.y[0] + self.y.mean()) / 2)
        np.testing.assert_allclose(w.sum(1), 1.0)

    def test_person_excluded_even_with_collisions(self):
        w, _ = model.spot_weights(self.spots % 2, self.test, True)
        np.testing.assert_allclose(w.diagonal(), 0)
        np.testing.assert_allclose(w.sum(1), 1.0)

    def test_mixed_panels_are_not_holdouts(self):
        records = [
            (int(i != j), 0, i, f"less patient #[{j}]")
            for i in [2, 12]
            for j in [12, 2]
        ]
        p, omit = heldouts(records, [2, 12], [0.0, 0.0], 1)
        self.assertEqual(p[omit].sum(), 0)
        self.assertEqual(p.sum(), 2)
        for bad in [
            records[:-1],
            records + records[:1],
            [(0, 1, 2, "#[12]")] + records[1:],
        ]:
            with self.assertRaises(ValueError):
                heldouts(bad, [2, 12], [0.0, 0.0], 1)

    def test_demo(self):
        root = Path(__file__).resolve().parents[1] / "studies/telomere/holdout"
        html = (root / "demo.html").read_text()
        for key in ["trees", "precision"]:
            d = json.loads((root / (key + ".json")).read_text())
            for split in ["seen", "omitted"]:
                self.assertIn(f"{d[split]['r2']:.3f}".replace("-", "−"), html)
        self.assertNotIn("fetch(", html)
