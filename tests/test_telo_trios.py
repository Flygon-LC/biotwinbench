import hashlib
import json
import unittest

import numpy as np

from studies.telomere.inheritance import families, trios


class TrioTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.random.default_rng(83).normal(size=(24, 6))
        self.beta = np.array(
            [[-0.13, 0.42, 0.25, 0.25, -0.08], [-0.17, 0.41, 0.24, 0, 0]]
        )
        self.counts = np.ones((1, len(self.rows)))
        self.counts[0, 0] = 4
        self.counts[0, -1] = 0

    def predict(self, rows):
        return trios.predictions(rows, self.beta, self.counts, True)

    def test_exclude_duplicates(self):
        changed = self.rows.copy()
        changed[0, 0] += 30000
        a, b = self.predict(self.rows), self.predict(changed)
        for k in a:
            self.assertAlmostEqual(a[k][0, 0], b[k][0, 0])

    def test_affine_outcome(self):
        changed = self.rows.copy()
        changed[:, 0] = changed[:, 0] * 400 + 5000
        a, b = self.predict(self.rows), self.predict(changed)
        for k in a:
            np.testing.assert_allclose(a[k] * 400 + 5000, b[k])

    def test_explicit_fit(self):
        pred = self.predict(self.rows)
        sample = self.rows[
            np.repeat(np.arange(len(self.rows)), self.counts[0].astype(int))
        ]
        design = np.c_[np.ones(len(sample)), sample[:, 1:]]
        slopes = np.linalg.lstsq(design, sample[:, 0], rcond=None)[0]
        self.assertAlmostEqual(
            np.r_[1, self.rows[-1, 1:]] @ slopes, pred["both"][0, -1]
        )
        mu, sd = sample.mean(0), sample.std(0)
        z = (self.rows[-1] - mu) / sd
        self.assertAlmostEqual(
            mu[0] + sd[0] * (z[1:] @ self.beta[0]), pred["dutch"][0, -1]
        )

    def test_exchange_parents(self):
        a, b = self.predict(self.rows), self.predict(self.rows[:, [0, 1, 3, 2, 5, 4]])
        for k, j in [
            ("swapped", "dutch"),
            ("symmetric", "symmetric"),
            ("mother", "father"),
            ("both", "both"),
            ("quadratic", "quadratic"),
        ]:
            np.testing.assert_allclose(a[k], b[j])

    def test_technical_control(self):
        tech = np.c_[self.rows, np.arange(len(self.rows))]
        a = self.predict(self.rows)
        b = trios.predictions(tech, self.beta, self.counts)
        np.testing.assert_allclose(a["dutch"], b["dutch"])
        self.assertFalse(np.allclose(a["both"], b["both"]))

    def test_artifacts(self):
        p = trios.HERE
        for name, digest in [("TRIOS", trios.PLAN), ("ROBUST", trios.ROBUST)]:
            self.assertEqual(
                hashlib.sha256((p / (name + ".md")).read_bytes()).hexdigest(), digest
            )
        a = json.loads((p / "trios.json").read_text())["primary"]
        self.assertAlmostEqual(
            3
            * (a["excluded_group_rmse_bp"]["dutch"] / a["rmse_bp"]["dutch"]) ** 2
            / 71,
            a["after"]["share_squared_error"],
            6,
        )
        self.assertEqual(families.build(), (p / "families.html").read_text())
