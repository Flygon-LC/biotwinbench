"""Small, invented cohorts exercise the paired analysis, without downloading data."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_crossing import design, fit
from studies.telomere.crossing.earlier import parse_labs
from studies.telomere.crossing.evaluate import draw, gain, summary
from studies.telomere.crossing.later import subset
from studies.telomere.crossing.sources import activity, eligible, verify


class Crossing(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(9)
        self.x = g.uniform(0.6, 1.5, (125, 11))
        self.x[:, 0] = g.uniform(61, 84, len(self.x))
        self.y = g.binomial(1, 0.25, len(self.x))

    def test_refits_omit_T(self):
        z = self.x.copy()
        z[:, 10] *= 2
        for mode in ["plain", "rich", "links", "boost"]:
            m = fit(self.x, self.y, "FB", mode, 2 if mode == "boost" else 0.01)
            np.testing.assert_array_equal(m.risk(z), m.risk(self.x))

    def test_clipping_uses_source(self):
        m = fit(self.x, self.y, "FBT", "plain", 0.01)
        z = self.x[:2].copy()
        z[:, 7:] = 100
        self.assertAlmostEqual(m.risk(z)[0], m.risk(z[:1])[0])
        z[:, 7:] = 10000
        self.assertAlmostEqual(m.risk(z)[0], m.risk(z[:1])[0])
        np.testing.assert_allclose(
            m.limits, np.percentile(self.x[:, 7:], [1, 99], axis=0)
        )

    def test_age_cap(self):
        m = fit(self.x, self.y, "FBT", "rich", 0.001)
        z = self.x.copy()
        z[:, 0] = 85
        ref = m.risk(z)
        z[:, 0] += 15
        np.testing.assert_array_equal(ref, m.risk(z))

    def test_product(self):
        limits = np.array([[0.1] * 4, [5] * 4])
        z = design(self.x, limits, "FB", "product")
        np.testing.assert_allclose(
            z[:, -1], np.log(self.x[:, 7]) * np.log(self.x[:, 8])
        )
        np.testing.assert_array_equal(z[:, :-1], design(self.x, limits, "FB", "rich"))

    def test_one_marker(self):
        z = subset(self.x, (8,))
        np.testing.assert_array_equal(z[:, 8], self.x[:, 8])
        self.assertTrue((z[:, [7, 9]] == 1).all())

    def test_crp_floor(self):
        row = list(" " * 1800)
        row[1666:1671] = "00.21"
        row[1783:1787] = "01.1"
        self.assertEqual(parse_labs("".join(row)), (2.1, 1.1))
        row[1783:1787] = "8888"
        self.assertIsNone(parse_labs("".join(row)))

    def test_invalid(self):
        a = np.ones(14)
        a[0] = 65
        self.assertTrue(eligible(a))
        for v in [np.nan, 0.0, -1.0]:
            a[8] = v
            self.assertFalse(eligible(a))
            with self.assertRaises(ValueError):
                design(a[None, :11], np.ones((2, 4)), "FB", "plain")

    def test_function(self):
        self.assertEqual(activity(2, False), 0)
        self.assertEqual(activity(2, False, us=True), 1)
        self.assertEqual(activity(None, True), 1)
        self.assertTrue(np.isnan(activity(4, False)))
        self.assertEqual(activity(4, False, inclusive=True), 1)
        self.assertTrue(np.isnan(activity(5, False, us=True)))

    def test_auc_and_brier(self):
        a = summary(np.array([0, 0, 1, 1]), np.array([0.0, 0.5, 0.5, 1.0]))
        self.assertEqual(a["auc"], 0.875)
        self.assertEqual(a["brier"], 0.125)
        self.assertAlmostEqual(gain(0.075, 0.1), 25)

    def test_units(self):
        d = np.zeros((8, 14))
        d[:, 12] = np.repeat([1, 2], 4)
        d[:, 13] = np.tile([1, 1, 2, 2], 2)
        for r in draw(d, 25, np.random.default_rng(10)):
            self.assertEqual(sum(r < 4), 4)
            np.testing.assert_array_equal(r[::2] + 1, r[1::2])

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "DEMO.xpt").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify(d)
