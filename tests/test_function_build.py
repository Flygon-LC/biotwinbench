"""Synthetic counterfactuals for the optional raw-survey builder."""

import unittest

from scripts import build_function as builder

try:
    import numpy as np
    import pandas as pd
except ImportError:
    np = pd = None


@unittest.skipIf(pd is None, "Raw survey checks need pandas and NumPy")
class TrainingOnlyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 250
        a = pd.DataFrame(
            {
                "RIDAGEYR": rng.integers(50, 70, n),
                "RIAGENDR": rng.integers(1, 3, n),
                "BMXHT": rng.normal(170, 10, n),
                "BMXWT": rng.normal(75, 12, n),
                "MSDPF": rng.normal(350, 80, n),
                **{
                    key: rng.normal(5, 1, n)
                    for key in [*builder.BLOOD.values(), "TELOMEAN"]
                },
            }
        )
        smoke = rng.integers(0, 3, n)
        a["current"], a["former"] = smoke == 1, smoke == 2
        self.fit, self.test = a.iloc[:180], a.iloc[180:]
        self.clock = {age: (age / 100) ** 2 for age in range(50, 70)}

    def transform(self, test):
        fit, held, scale = builder.transform(self.fit, test, "knee", self.clock)
        return fit[0], held[0], scale

    def test_test_outcomes_never_enter_transforms(self):
        fit, test, scale = self.transform(self.test)
        f, t, s = self.transform(self.test.assign(MSDPF=self.test.MSDPF + 40))
        self.assertEqual(scale, s)
        np.testing.assert_array_equal(f, fit)
        np.testing.assert_array_equal(t[:, 1:], test[:, 1:])
        np.testing.assert_allclose(t[:, 0] - test[:, 0], 40 / scale)

    def test_no_centering_on_later_cohort(self):
        fit, test, scale = self.transform(self.test)
        changed = self.test.copy()
        changed.loc[changed.index[0], "LBXSAL"] += 100
        f, t, s = self.transform(changed)
        self.assertEqual(scale, s)
        np.testing.assert_array_equal(f, fit)
        np.testing.assert_array_equal(t[1:], test[1:])
        self.assertEqual(np.flatnonzero(t[0] != test[0]).tolist(), [1, 9, 17])
        x, *_ = builder.blocks(self.fit, "knee", self.clock)
        np.testing.assert_allclose(x.T @ fit / len(x), 0, atol=1e-10)
        np.testing.assert_allclose(np.mean(fit**2, axis=0), 1, atol=1e-10)
