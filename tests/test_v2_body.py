"""Synthetic body forecast contract and isolation tests."""

import copy
import math
import unittest

from biotwinbench.challenge.v2_body import BODY_DEFAULT, BODY_RULES, forecast

STATIC = dict.fromkeys(BODY_DEFAULT, 0)


def case():
    return {
        "age": 61,
        "injured": 4,
        "repair": 0.72,
        "clearance": 0.67,
        "visits": [
            [
                [0.77 - 0.01 * i + year * 0.05, 0.01 * i, 0.03 + i * 0.005]
                for i in range(10)
            ]
            for year in (0, 1)
        ],
    }


class BodyTest(unittest.TestCase):
    def test_two_input_visits_only_both_modes(self):
        data = case()
        original = copy.deepcopy(data)
        for mode in (True, False):
            result = forecast(data, BODY_DEFAULT, isolated=mode)
            self.assertEqual(data, original)
            future = {"visits": data["visits"] + [None, object(), "invalid"]}
            self.assertEqual(
                forecast(data | future, BODY_DEFAULT, isolated=mode), result
            )
        self.assertEqual(forecast(data, STATIC), [data["visits"][1]] * 3)
        self.assertTrue(
            BODY_RULES and all(isinstance(rule, str) for rule in BODY_RULES)
        )

    def test_time_and_fixed_history(self):
        data = case()
        prog = STATIC | {"damage": "age/1000 + hit*(f1-f0)"}
        pred = forecast(data, prog)
        for idx, steps in enumerate((1, 3, 5)):
            for i, row in enumerate(pred[idx]):
                factor = math.prod(
                    1 - (62 + t) / 1000 - 0.05 * (i == 4) for t in range(steps)
                )
                self.assertAlmostEqual(row[0], data["visits"][1][i][0] * factor)

    def test_all_transfers_use_old_pools(self):
        rates = {
            "damage": 0.5,
            "heal": 0.25,
            "arrest": 0.5,
            "loss": 0.25,
            "clear": 1,
            "refill": 1,
        }
        data = case()
        data["visits"][1][0] = [0.5, 0.125, 0.125]
        self.assertEqual(forecast(data, rates)[0][0], [0.4375, 0.125, 0.1875])

    def test_permutation_and_no_index_lookup(self):
        data = case()
        perm = [3, 6, 4, 9, 8, 2, 0, 1, 5, 7]
        alt = data | {
            "visits": [[row[i] for i in perm] for row in data["visits"]],
            "injured": perm.index(data["injured"]),
        }
        prog = BODY_DEFAULT | {"arrest": "p + 0.04*hit"}
        for mode in (True, False):
            expected = [
                [row[i] for i in perm] for row in forecast(data, prog, isolated=mode)
            ]
            self.assertEqual(forecast(alt, prog, isolated=mode), expected)

    def test_remote_ablation_and_synchronous_updates(self):
        data = case()
        data["visits"][1] = [[0.5, 0, 0] for _ in range(10)]
        changed = copy.deepcopy(data)
        changed["visits"][1][0] = [0.5, 0.18, 0.09]
        prog = STATIC | {"damage": "remote_p+remote_v", "clear": 1, "refill": 1}
        pred = forecast(changed, prog)
        self.assertEqual(pred[0][0][0], 0.59)
        self.assertAlmostEqual(pred[0][1][0], 0.5 * (1 - 0.27 / 9))
        self.assertNotEqual(pred, forecast(data, prog))
        isolated = forecast(changed, prog, isolated=True)
        self.assertAlmostEqual(isolated[0][0][0], 0.5 * (1 - 0.27) + 0.09)
        for a, b in zip(isolated, forecast(data, prog, isolated=True), strict=True):
            self.assertEqual(a[1:], b[1:])

    def test_conservation_with_extreme_initial_pools(self):
        for pool in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]):
            for age in (32, 83):
                data = case() | {"age": age, "repair": 1, "clearance": 1}
                data["visits"][1][0] = pool
                for isolated in (False, True):
                    for visit in forecast(data, BODY_DEFAULT, isolated=isolated):
                        self.assertEqual(len(visit), 10)
                        for r in visit:
                            self.assertEqual(len(r), 3)
                            self.assertGreaterEqual(min(r), 0)
                            self.assertLessEqual(math.fsum(r), 1 + 1e-12)

    def test_rejects_bad_flows_and_unavailable_inputs(self):
        for invalid in (
            {"damage": -0.1},
            {"heal": 0.6, "loss": 0.5},
            {"arrest": math.nan},
            {"clear": 1.1},
            {"refill": True},
            {"heal": "f2"},
            {"loss": "organ"},
            {"arrest": "age.real"},
            {"arrest": "1/0"},
            {"extra": 0},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                forecast(case(), STATIC | invalid)
        bad = case()
        bad["visits"][0][1] = [0.4, 0.5, 0.2]
        with self.assertRaises(ValueError):
            forecast(bad, STATIC)
