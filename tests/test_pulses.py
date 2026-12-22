"""Held-out timing predictions, without access to the generating mechanism."""

from itertools import product
import json
from math import fsum, tanh
from random import Random
import unittest

from biotwinbench.challenge import pulses
from biotwinbench.challenge.controls import controls


class TestPulses(unittest.TestCase):
    def test_centered_tables_remove_every_lower_order_margin(self):
        table = pulses._table(Random(91))
        for axis in range(3):
            for others in product((-1, 0, 1), repeat=2):
                self.assertAlmostEqual(fsum(table[others[:axis]+(v,)+others[axis:]]
                                            for v in (-1, 0, 1)), 0.)

    def test_forecast_on_separate_law_and_rotated_clock(self):
        # Three independently selected interactions with nonuniform amplitudes.
        # No random table, generator or basis construction is used.
        rng = Random(502)
        window = [1, 3, 2, 0, 0, 1, 1, 1, 2, 1, 0]

        def record():
            return [[rng.randrange(-1, 2) for _ in window] for _ in range(5)]

        def predict(x):
            a, b, c, d, e = x
            return tanh(fsum(w*(.16*a[t]*b[t-2]*d[t-1]
                                -.12*d[t-2]*e[t]*(2-3*c[t]**2)
                                +.11*(2-3*a[t-1]**2)*c[t-2]*e[t])
                              for t, w in enumerate(window)))

        calibration = [record() for _ in range(200)]
        queries = [record() for _ in range(8)]
        expected = list(map(predict, queries))
        obs = {"window": window, "calibration": [[x, predict(x)] for x in calibration],
               "queries": queries}
        for _ in range(2):
            result = pulses.recover(obs)
            for i, value in enumerate(expected):
                self.assertAlmostEqual(result[f"y{i}"], value, places=7)
            obs["window"] = obs["window"][2:]+obs["window"][:2]
            for panel in calibration+queries:
                for line in panel:
                    line[:] = line[2:]+line[:2]

    def test_validation_rejects_false_fit(self):
        data, _ = pulses._assay(Random(202), pulses.WINDOWS["pol_p1"])
        data["calibration"][-1][1] += .05
        with self.assertRaisesRegex(ValueError, "Insufficient pulse calibration"):
            pulses.recover(data)

    def test_heldout_predictions_and_histograms(self):
        for case in pulses.cases("pulse-check"):
            data = json.loads(json.dumps(case.observations))
            self.assertEqual(set(data), {"channels", "calibration", "queries", "window"})
            self.assertEqual(len(data["queries"]), 8)
            self.assertEqual(len(data["calibration"]), 196)
            histograms = [[sorted(row) for row in x] for x in data["queries"]]
            self.assertTrue(all(v == histograms[0] for v in histograms))
            self.assertTrue(all(x not in data["queries"] for x, _ in data["calibration"]))
            for key, value in pulses.recover(data).items():
                self.assertAlmostEqual(case.values[key], value, delta=1e-6)
            attempts = dict(controls(case))
            self.assertEqual(len(attempts), 9)
            for rule, estimate in attempts.items():
                if rule != "structural":
                    self.assertEqual(len(set(estimate.values())), 1)
                self.assertTrue(any(abs(case.values[k]-v) > case.tolerances[k]
                                    for k, v in estimate.items()), rule)
