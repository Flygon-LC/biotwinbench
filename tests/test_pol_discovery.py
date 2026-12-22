"""Discovery round: blind identification and independent timing boundary checks."""

import json
import unittest

from biotwinbench.challenge import pol_discovery as pd
from biotwinbench.challenge.rounds import check, encode, task_for


class PolymeraseDiscoveryTests(unittest.TestCase):
    def test_blind_replay(self):
        for seed in (9, 67, 2**127 + 4):
            cases = pd.cases(seed)
            self.assertEqual([c.id for c in cases], ["pol_d1", "pol_d2"])
            self.assertLess(len(encode([c.observations for c in cases])), 50_000)
            for c, solve in zip(cases, (pd.solve_duplex, pd.solve_clocks), strict=True):
                data = json.loads(encode(c.observations))
                if "clocks" in data:
                    data["clocks"].reverse()
                    for panel in data["clocks"]:
                        panel["measurements"].reverse()
                result = solve(data)
                self.assertEqual(result.keys(), c.values.keys())
                for k, v in result.items():
                    self.assertAlmostEqual(v, c.values[k], delta=c.tolerances[k] / 100)
                outcomes = check(c, task_for("polfidelitybench", c))
                self.assertTrue(outcomes.pop("oracle"))
                self.assertEqual(len(outcomes), 9)
                self.assertFalse(any(outcomes.values()))

    def test_unseen_orientation_orbit(self):
        case = pd.cases(33)[0]
        obs = json.loads(encode(case.observations))
        orbit = pd._orient(obs["query"][0])
        obs["query"] = list(orbit)
        values = pd.solve_duplex(obs)
        weights = [values[k] for k in ("direct", "reverse", "swap", "both")]
        self.assertAlmostEqual(sum(weights), 1)
        self.assertTrue(all(0 < x < weights[0] for x in weights[1:]))
        self.assertAlmostEqual(values["clean1"], case.values["clean4"])
        for i in range(4):
            mixed = sum(weights[j] * values[f"clean{i ^ j}"] for j in range(4))
            self.assertAlmostEqual(mixed, values[f"bulk{i}"])

        # A constant series cannot establish four independent orientation spaces.
        obs["readings"] = dict.fromkeys(obs["readings"], .2)
        with self.assertRaises(ValueError):
            pd.solve_duplex(obs)

    def test_wrapped_gates_and_offsets(self):
        # Two fixed two-tick passages plus one fixed two-tick offset land
        # in residue one modulo five. A width-three gate covers it at 4,0,1.
        self.assertEqual(pd._folded([0., 0., 1.], [0., 0., 1., 0., 0.], 2, 3), [1, 1, 0, 0, 1])
        data = pd.cases(21)[1].observations
        law, mean, gates = pd._timing_law(data)
        self.assertTrue(all(p >= 0 for p in law))
        self.assertLessEqual(sum(law), 1)
        self.assertGreater(mean, 1)
        self.assertTrue(all(0 <= v <= 1 for v in gates))

    def test_ready_windows_and_restarts(self):
        # One deterministic tick per passage. With no window the left
        # lane must restart exactly once to meet the right at time two.
        self.assertEqual(pd._paired_chain([(0., 1.)], 2, 0, 0), (1, 2))
        self.assertEqual(pd._pair_renewal([0., 1., 0.], 2, 0, 0), (1, 2))
        self.assertEqual(pd._pair_renewal([0., 1., 0.], 2, 1, 0, restart=False), (1, 2))
        # With a geometric duration, by tick two the right lane must have
        # two successes. The left needs at least one in two given window 1.
        expected = (.5**2 * .75, 2)
        self.assertEqual(pd._paired_chain([(0., .5)], 2, 1, 0), expected)
        self.assertEqual(pd._pair_renewal([0., .5, .25], 2, 1, 0), expected)
