import hashlib
import json
import unittest
from dataclasses import replace

import numpy as np

from biotwinbench.simulators.telomere_order import OrderModel, standardized_ranks
from studies.telomere.inheritance import explorer, orders, weights
from studies.telomere.inheritance.rank_sources import Pair, grid


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.pairs = []
        for f in [1, 2, 3]:
            for i in range(1 if f != 3 else 2):
                for m in (True, False):
                    x = np.arange(6)
                    self.pairs.append(
                        Pair(f, i, m, m == (f == 3), i == 0, x, np.roll(x, f + i + m))
                    )

    def test_midranks(self):
        x = standardized_ranks([10, 20, 30, 30])
        self.assertAlmostEqual(x.mean(), 0)
        self.assertAlmostEqual(x.std(), 1)
        self.assertEqual(x[2], x[3])
        np.testing.assert_allclose(x, standardized_ranks([3, 4, 100, 100]))
        for bad in ([], [8], [9, 9], [4, np.nan], [[0, 1]]):
            with self.assertRaises(ValueError):
                standardized_ranks(bad)

    def test_carrier_pair(self):
        m = OrderModel.fit([([1, 3, 4], [5, 7, 8])])
        for a in (False, True):
            for b in (False, True):
                np.testing.assert_allclose(
                    m.step([4, 7, 8], parent_carrier=a, child_carrier=b),
                    standardized_ranks([1, 2, 3]) * (not (a and b)),
                    atol=1e-14,
                )
        with self.assertRaises(ValueError):
            m.step([1, 2], parent_carrier=None, child_carrier=False)
        with self.assertRaises(ValueError):
            OrderModel.fit([([1, 2], [1, 3, 2])])

    def test_equal_studies(self):
        self.assertAlmostEqual(
            OrderModel.fit([([2, 1], [1, 2]), (np.arange(30), np.arange(30))]).slope, 0
        )

    def test_plot_grid(self):
        np.testing.assert_array_equal(grid([10.0, 20.0, 5.0, 14.999]), [1, 3, 0, 2])
        for v in ([1.0, 1.0, 3.0], [1.0, 2.0, 3.1], [1, np.nan], [3, 3]):
            with self.assertRaises(ValueError):
                grid(v)

    def test_unseen_family(self):
        altered = [
            replace(p, target=p.target[::-1]) if p.family == 3 else p
            for p in self.pairs
        ]
        for mode in ("linear", "cubic", "maternal", "both"):
            for p, q in zip(self.pairs, altered):
                if p.family == 3:
                    np.testing.assert_allclose(
                        orders.refit(self.pairs, p, mode),
                        orders.refit(altered, q, mode),
                    )

    def test_quadratic_identity(self):
        records = weights.curve(self.pairs, 0.42)
        for i, (a, b, c, control) in enumerate(records["abc_control"], 1):
            self.assertEqual(c, control)
            for frac in [0, 0.04, 0.5, 1]:
                loss = []
                for p in self.pairs:
                    if p.family == i:
                        y = standardized_ranks(p.target)
                        z = (1 - frac) * orders.refit(
                            self.pairs, p, "linear"
                        ) + frac * orders.refit(self.pairs, p, "both")
                        loss.append(np.mean((y - z) ** 2))
                self.assertAlmostEqual(np.mean(loss), c + frac * (b + a * frac))

    def test_interval(self):
        lo, hi = weights.interval([(1, -0.4, 1, 1), (1, -0.7, 1, 1)])
        self.assertAlmostEqual(lo, 0)
        self.assertAlmostEqual(hi, 0.4)
        self.assertIsNone(weights.interval([(1, 1, 1, 1)]))
        self.assertIsNone(weights.interval([(0, 0, 1, 1)]))

    def test_tied_retrieval(self):
        y = np.arange(8)
        self.assertEqual(orders.recall(y, y), 1)
        self.assertEqual(orders.recall(-y, y), 0)
        self.assertEqual(orders.recall(y * 0, y), 0.25)

    def test_archive(self):
        root = orders.HERE
        for file, pin in [("RANK", orders.PLAN), ("WEIGHT", weights.PLAN)]:
            self.assertEqual(
                hashlib.sha256((root / (file + ".md")).read_bytes()).hexdigest(), pin
            )
        d = json.loads((root / "orders.json").read_text())
        self.assertEqual(d["n_points"], 536)
        w = json.loads((root / "weights.json").read_text())["full"]
        for name, key in [
            ("both", "both"),
            ("parent_carrier", None),
            ("external", "proposal"),
            ("maternal", "maternal"),
        ]:
            if key:
                np.testing.assert_allclose(
                    w[name]["end"]["mse"], [f[key] for f in d["family_mse"]], atol=1e-7
                )
        self.assertEqual(explorer.build(), (root / "explorer.html").read_text())
