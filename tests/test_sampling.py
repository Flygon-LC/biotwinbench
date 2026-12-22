import unittest

from biotwinbench.discovery import cohorts, sampling


class SamplingTest(unittest.TestCase):
    def test_reconstruction_and_shared_draws(self):
        for i in (0, 14, 28):
            public, key = cohorts.make("future", i, 199)
            for early, target in ((True, "baseline"), (False, "reference")):
                predicted = sampling._reference(public, sampling._project(public, cohorts._cohort(early)))
                for field, vector in predicted.items():
                    for actual, wanted in zip(vector, key[target][field]):
                        self.assertAlmostEqual(actual, wanted, places=6)
        cases = [(public, key["scales"])] * 2
        stats = sampling.audit(cases, draws=20)
        self.assertEqual(stats, sampling.audit(cases, draws=20))
        self.assertTrue(set(stats["pass_counts"]) <= {0, 2})
        with self.assertRaises(ValueError):
            sampling.audit([])
