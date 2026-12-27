import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_donor as d
from studies.telomere.donor import sources


class Donor(unittest.TestCase):
    def setUp(self):
        self.curve = (np.array([0.25, 0.5, 1.5]), np.array([0.9, 0.7, 0.6]), [10, 7, 6])
        self.n = np.array([10, 20, 40])

    def test_variance(self):
        t, y, _ = self.curve
        point, sd = d.horizon(t, y, 1)
        self.assertEqual(point, 0.7)
        self.assertAlmostEqual(sd**2, 0.7**2 * (1 / 90 + 4 / 63))
        self.assertGreater(sd**2, 0.7 * 0.3 / 10)

    def test_unsupported(self):
        for y in [0, 2.6]:
            with self.assertRaises(ValueError):
                d.horizon(*self.curve[:2], y)
        for invalid in [[0.8, 0.9, 0.7], [0.9, 0.8, 0], [0.9, 0.8, np.nan]]:
            with self.assertRaises(ValueError):
                d.horizon(self.curve[0], invalid, 2)

    def test_bounds(self):
        self.assertEqual(d.completion_bounds(self.curve, 1), (7, 8))
        self.assertEqual(d.event_counts(self.curve, 1), (3, 3))
        self.assertEqual(d.supported_counts(self.curve, 2), (6, 6))
        with self.assertRaises(ValueError):
            d.completion_bounds((np.array([0.5, 1]), None, [20, 9]), 1)

    def test_empirical(self):
        q = np.array([0.8, 0.7, 0.4])
        successes = np.array([4, 16, 22])
        individual = np.concatenate(
            [
                np.r_[np.ones(a), np.zeros(n - a)]
                for a, n in zip(successes, self.n, strict=True)
            ]
        )
        self.assertAlmostEqual(
            d.brier(q, successes / self.n, self.n),
            np.mean((np.repeat(q, self.n) - individual) ** 2),
        )

    def test_flat(self):
        a = np.array([0.7, 0.7, 0.9])
        r = d.risks(a, a, a[:2], self.n, self.n)
        for k in ["age", "best_age", "older_centered", "older_pooled", "reversed"]:
            self.assertEqual(r[k], 0)

    def test_oracle(self):
        rng = np.random.default_rng(2)
        a, b, c = rng.random((3, 100, 3))
        out = d.risks(a, b, c[:, :2], self.n, self.n[::-1])
        np.testing.assert_allclose(
            out["older_centered"] - out["older_calibration_cost"], out["older_best_age"]
        )
        self.assertTrue(np.all(out["older_centered"] <= out["max_possible"]))
        self.assertTrue(np.all(out["age"] >= out["best_age"]))

    def test_label_symmetry(self):
        a = np.array([0.2, 0.8, 0.4])
        b = np.array([0.3, 0.9, 0.45])
        idx = [1, 0, 2]
        r = d.risks(a, b, b[:2], self.n, self.n)
        s = d.risks(a[idx], b[idx], b[idx][:2], self.n[idx], self.n[idx])
        for k in ["age", "older_pooled", "best_age", "age_shifted", "older_centered"]:
            self.assertAlmostEqual(r[k], s[k])

    def test_prediction_range(self):
        with self.assertRaises(ValueError):
            d.brier(np.array([1.1, 0.8, 0.7]), np.ones(3), self.n)

    def test_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / next(iter(sources.FILES))).write_bytes(b"different")
            with self.assertRaises(ValueError):
                sources.verify(Path(folder))

    def test_archive(self):
        data = json.loads((Path(sources.__file__).parent / "results.json").read_text())
        for k in ["os", "rfs"]:
            a = data[k]["one"]
            b = data[k]["two"]
            for rule in ("brier", "log"):
                self.assertLess(a["audit"][rule + "_chart_outer"][1], 0)
                self.assertGreater(b["audit"][rule + "_chart_outer"][1], 0)
                if k == "os":
                    self.assertLess(b["audit"][rule + "_chart_outer"][0], 0)
                else:
                    self.assertGreater(b["audit"][rule + "_chart_outer"][0], 0)
                self.assertLess(np.max(a["mix"][rule]), 0)
                self.assertLess(np.min(b["mix"][rule]), 0)
                self.assertGreater(np.max(b["mix"][rule]), 0)
            self.assertLess(b["joint"]["age"][0], 0)
            self.assertGreater(b["joint"]["age"][1], 0)

    def test_no_effect_control(self):
        data = json.loads((Path(sources.__file__).parent / "results.json").read_text())[
            "external"
        ]["squared_log_error"]
        for k in ["china", "us"]:
            self.assertTrue(np.all(np.array(data["no_effect"]) < data[k]))
