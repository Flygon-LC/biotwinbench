import json
import unittest

import numpy as np

from studies.telomere.assay_transfer import audit
from studies.telomere.assay_transfer import evaluate as ev
from studies.telomere.assay_transfer import specificity as sp


class Lab(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.train = rng.normal(size=(80, 4))
        self.train[:, [0, 2, 3]] = self.train[:, [0, 2, 3]] > 0
        self.test = self.train[:30].copy()

    def test_discard_inferred(self):
        sample = ("fixture", 2, None, None, "NEG", "ALT", "ATRX_mut")
        a = ev.glioma([sample, ("other", 1, None, None, "NA", "ALT", "ATRX_mut")])
        np.testing.assert_array_equal(a, [[1, 1, 0, 0]])
        with self.assertRaises(ValueError):
            ev.glioma([sample, sample])
        with self.assertRaises(ValueError):
            ev.glioma([("other", 0, None, None, "NEG", "ALT", "ATRX_mut")])

    def test_no_label_input(self):
        p, _ = ev.forecast(self.train, self.test)
        self.test[:, 2] = 1 - self.test[:, 2]
        q, _ = ev.forecast(self.train, self.test)
        for k in p:
            np.testing.assert_array_equal(p[k], q[k])

    def test_no_batch_normalization(self):
        p, _ = ev.forecast(self.train, self.test)
        self.test[2:, 1] += 99
        q, _ = ev.forecast(self.train, self.test)
        for k in p:
            np.testing.assert_array_equal(p[k][:2], q[k][:2])

    def test_inner_fold(self):
        f = sp.split(len(self.train), 809)
        x = self.train[:, [0, 3]]
        p, _ = sp.held(x, self.train, f, tune=True)
        self.train[f == 0, 2] = 1 - self.train[f == 0, 2]
        q, _ = sp.held(x, self.train, f, tune=True)
        for k in p:
            np.testing.assert_array_equal(p[k][f == 0], q[k][f == 0])

    def test_second_solver(self):
        p, _ = ev.forecast(self.train, self.test)
        q = audit.second(self.train[:, :2], self.train[:, 2], self.test[:, :2])
        np.testing.assert_allclose(p["both"], q, atol=1e-6)

    def test_cutoffs(self):
        self.assertEqual(ev.hard(np.array([1, 2, 2, 5]), np.array([0, 1, 1, 1])), 1.5)
        self.assertEqual(ev.hard(np.array([1, 2]), np.array([1, 0])), -np.inf)

    def test_public_gates(self):
        a = json.loads((ev.HERE / "results.json").read_text())
        self.assertTrue(a["ratio_met"])
        self.assertFalse(a["both_met"])
        b = json.loads((ev.HERE / "specificity.json").read_text())
        self.assertTrue(b["internal"]["refit_met"])
        self.assertLess(b["microscopy"]["ranges"]["both over cca"][0], 0)
