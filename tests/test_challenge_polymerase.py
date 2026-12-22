"""Independent checks of the polymerase challenge generation and blind inverse path."""

import json
import math
import unittest
from itertools import product

from biotwinbench.challenge import polymerase as pol
from biotwinbench.challenge.controls import controls


class PolymeraseInverseTests(unittest.TestCase):
    def test_round_trip_without_private_state(self):
        solvers = [pol._mosaic_replay, pol._bottleneck_replay, pol._repair_replay, pol._collision_replay]
        for seed in (0, 2917, 2**127 + 13):
            for i, (case, solve) in enumerate(zip(pol.cases(seed), solvers, strict=True), 15):
                with self.subTest(seed=seed, task=i):
                    self.assertEqual(case.id, f"pol_x{i}")
                    data = json.loads(json.dumps(case.observations))
                    data["rows"].reverse()
                    recovered = solve(data)
                    self.assertEqual(recovered.keys(), case.values.keys())
                    for key, v in recovered.items():
                        self.assertAlmostEqual(v, case.values[key], delta=case.tolerances[key])
                    for name, predictions in controls(case):
                        self.assertTrue(any(
                            abs(v - case.values[k]) > case.tolerances[k] for k, v in predictions.items()
                        ), name)

                    # An impossible observation must invalidate the inverse fit.
                    for key in data["rows"][0]["y"]:
                        data["rows"][0]["y"][key] = -1000
                    with self.assertRaises(ValueError):
                        solve(data)

    def test_founder_disjointness(self):
        # A depth-seven mark is on exactly one leaf. It cannot be shared.
        for method in ("direct", "replay"):
            only, shared, singleton, triple, multiple = pol._footprint(14, 6, method)[-1]
            self.assertEqual((shared, triple, multiple), (0, 0, 0))
            self.assertEqual(only, 14 / 128)
            self.assertEqual(singleton, only)
        dormant = pol._intensities(4, .52, 0, 1)
        self.assertEqual(dormant[:3], [(0, 0, 0)] * 3)
        self.assertAlmostEqual(dormant[3][0], 16 * (1 - math.exp(-.5)))

    def test_partition_before_rebound(self):
        params = (10, 12, 1, 1, 3)
        query = [21, 1.1]
        joint = pol._joint(params, query, "direct")
        self.assertAlmostEqual(sum(map(sum, joint)), 1)
        for observed, expected in zip(joint, pol._joint(params, query, "replay"), strict=True):
            for p, q in zip(observed, expected, strict=True):
                self.assertAlmostEqual(p, q)
        result = pol._bottleneck_answer(params, query)
        self.assertAlmostEqual(result["a_mean"], 21 / 64)
        self.assertAlmostEqual(result["b_mean"], 21 / 64)
        self.assertLess(result["discordance"], result["conditional"])
        # Replacing the disjoint draw by two independent samples preserves
        # both marginals but destroys the paired tail.
        naive = pol._bottleneck_answer(params, query, "iid")
        for channel in ("a", "b"):
            for metric in ("mean", "var", "p95"):
                k = channel + "_" + metric
                self.assertAlmostEqual(naive[k], result[k])
        self.assertGreater(abs(naive["conditional"] - result["conditional"]), .001)

    def test_repair_cliff_outside_calibration(self):
        for params in product(*pol._PHASE, pol._CAPACITY, pol._THRESHOLD):
            for x in pol._REPAIR_DESIGNS:
                self.assertEqual(pol._repair(params, *x)["first"], 0)
        case = pol.cases(23)[2]
        gold = case.values
        self.assertIn(gold["first"], range(1, 10))
        self.assertGreater(gold["peak"], case.shortcut["peak"])
        remaining = .82**5 * math.prod(1 - gold["alpha"] * v for v in pol._PULSE)
        inputs = sum(case.observations["query"][:2])
        queues_and_outputs = sum(gold[k] for k in ("p_queue", "m_queue", "p_resolved", "m_resolved", "dilution"))
        self.assertAlmostEqual(inputs, inputs * remaining + queues_and_outputs)

    def test_refractory_boundary(self):
        # Fair coin, no thinning. A switch occurs on the second head and
        # suppresses the next two draws. Only first hits at ticks 3 or 4
        # would leave the detector cooling into a hypothetical fifth tick.
        for solve in (pol._collision, pol._renewal):
            stats = solve((0, 1, 1, 2, 2), [math.log(2) / .18] * 4, [0] * 4)
            self.assertAlmostEqual(stats["first"], 11 / 16)
            self.assertAlmostEqual(stats["events"], 11 / 16)
            self.assertAlmostEqual(stats["second"], 0)
            self.assertAlmostEqual(stats["cooling"], 7 / 16)
            self.assertAlmostEqual(stats["pending"], 4 / 16)
            self.assertAlmostEqual(stats["first_tick"], 32 / 11)
