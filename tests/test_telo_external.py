"""Research module checks on synthetic arrays."""

import unittest

import numpy as np
from scipy.special import logit

from biotwinbench.simulators import telomere_external as link
from studies.telomere.external import calibration as cal
from studies.telomere.external import evaluate as ev


class External(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(21)
        self.a = np.c_[
            r.normal(size=50), r.dirichlet(np.ones(19), size=50), np.arange(50) % 2
        ]
        self.b = np.c_[
            r.normal(size=32), r.dirichlet(np.ones(19), size=32), np.arange(32) % 3 == 0
        ]

    def test_frozen_no_batch(self):
        p = link.frozen([2])[0]
        self.assertAlmostEqual(link.frozen([2, -9, 90])[0], p)
        self.assertGreater(p, link.frozen([0])[0])
        with self.assertRaises(ValueError):
            link.frozen([np.inf])

    def test_profile_format(self):
        for other in [self.a[:, :-2], self.a.copy(), self.a[:, :-1] * 2]:
            with self.assertRaises(ValueError):
                link.designs(other, True)

    def test_no_target_dependency(self):
        p, _ = ev.predict([self.a], self.b, True)
        b = self.b.copy()
        b[:, -1] = 1 - b[:, -1]
        q, _ = ev.predict([self.a], b, True)
        for k in p:
            np.testing.assert_array_equal(p[k], q[k])
        b[1:, 0] += 40
        z, _ = ev.predict([self.a], b, True)
        for k in p:
            self.assertAlmostEqual(p[k][0], z[k][0])

    def test_content_omitted(self):
        n = self.b.copy()
        n[:, 0] *= -7
        p, _ = ev.predict([self.a], self.b, True)
        q, _ = ev.predict([self.a], n, True)
        np.testing.assert_allclose(p["profile"], q["profile"])

    def test_profiles_omitted(self):
        n = self.b.copy()
        n[:, 1:-1] = n[::-1, 1:-1]
        p, _ = ev.predict([self.a], self.b, True)
        q, _ = ev.predict([self.a], n, True)
        np.testing.assert_allclose(p["square"], q["square"])
        np.testing.assert_allclose(p["amount"], q["amount"])

    def test_odds_shift(self):
        x = self.a[:, :4]
        for freq in (0.03, 0.5, 0.999):
            p = link.match_frequency(x, freq)
            np.testing.assert_allclose(p.mean(0), freq)
            np.testing.assert_allclose(
                np.diff(logit(p), axis=0), np.diff(x, axis=0), atol=1e-8
            )
        with self.assertRaises(ValueError):
            link.match_frequency(x, 1)

    def test_single(self):
        y = self.a[:, -1]
        self.assertEqual(link.strongest(np.c_[y * 0, self.a[:, 0], -y, y], y), 2)

    def test_aggregate(self):
        z = cal.calculate(self.a, self.b)
        p, _ = ev.predict([self.a], self.b, True)
        v = ev.gain(p, self.b[:, -1], True)
        self.assertAlmostEqual(z["raw joint vs amount"], v["amount"])
        self.assertAlmostEqual(z["match error oracle"], np.var(self.b[:, -1]))
        self.assertEqual(z["balanced error oracle"], 0.25)

    def test_constant_profile(self):
        self.b[:, 1:-1] = 1 / 19
        _, m = ev.predict([self.a], self.b, True)
        self.assertEqual(
            link.matched_shuffle(m["joint"], self.b[:, :-1], self.b[:, -1], 2, 75), 1
        )
