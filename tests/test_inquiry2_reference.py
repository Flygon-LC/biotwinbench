"""Budget, identification and prospective predictions for the inquiry-2 solver."""

import json
import unittest

from biotwinbench.challenge.inquiry2 import Inquiry2
from biotwinbench.challenge.inquiry2_reference import solve


def _wire(value):
    return json.loads(json.dumps(value, allow_nan=False))


class Inquiry2ReferenceTest(unittest.TestCase):
    def _check_design(self, action, runs):
        gate, cut = action["model"]["gate"], action["model"]["cut"]
        self.assertEqual(len(runs), 9)
        for rows in runs[:6]:
            for j in range(3):
                self.assertEqual(sum(x[j] < -0.5 for x in rows), 8)
                self.assertEqual(sum(x[j] > 0.5 for x in rows), 8)
        # Check the evidence using only active experiment inputs. Neither
        # passive records nor future proposed tests can supply this bracket.
        probes = {x[gate] * 4096 for rows in runs[6:] for x in rows}
        if cut > -2047:
            self.assertIn(cut - 1, probes)
        if cut < 2047:
            self.assertIn(cut, probes)
        a, b, c = action["tests"]
        for rows in (a, b, c):
            self.assertNotIn(rows, runs)
        self.assertEqual((a[0], a[-1]), (b[0], b[-1]))
        self.assertEqual(sorted(a), sorted(b))
        self.assertNotEqual(a, b)
        self.assertEqual(a[-1][gate] * 4096, cut - 1)
        updated = a[-1].copy()
        updated[gate] = cut / 4096
        self.assertEqual(c, [*a[:-1], updated])

    def test_calibration_from_public_json(self):
        for seed in (0, 1, 2, 19, 32, 49):
            with self.subTest(seed=seed):
                runs = []
                lab = Inquiry2(f"calibration-{seed}")

                def experiment(rows, runs=runs, lab=lab):
                    runs.append(_wire(rows))
                    return _wire(lab.step({"run": runs[-1]}))

                action = _wire(solve(_wire(lab.packet()), experiment))
                self._check_design(action, runs)
                result = lab.step(action)
                self.assertTrue(result["passed"], result)
                self.assertGreaterEqual(result["min_separation"], 0.02)
                self.assertLess(result["observed_max_error"], 1e-10)
                self.assertLess(result["hidden_max_error"], 1e-10)

    def test_cut_endpoints_and_equality(self):
        # A separate sparse recurrence exercises exact zero denominator
        # weights and all three distinct lags without calling the grader.
        def response(rows, cut):
            values = []
            y = 0.0
            for t, (x0, x1, x2) in enumerate(rows):
                a = rows[max(0, t - 3)][0]
                b = rows[max(0, t - 1)][1]
                c = rows[max(0, t - 2)][2]
                base = 0.3 if x1 * 4096 >= cut else -0.3
                y = (base + 0.1*x0 - 0.2*x2 + 0.25*a - 0.4*b + 0.3*c + 0.2*y + 0.03*x1*b) / (
                    1 + 0.15*x2*x2 + 0.1*y*y
                )
                values.append(y)
            return values

        for cut in (-2047, 0, 2047):
            with self.subTest(cut=cut):
                runs = []

                def experiment(rows, cut=cut, runs=runs):
                    runs.append(_wire(rows))
                    return {"y": response(rows, cut)}

                packet = {"track": "inquiry-2", "budget": 9, "passive": []}
                action = solve(packet, experiment)
                model = action["model"]
                self.assertEqual((model["gate"], model["lags"], model["cut"]), (1, [3, 1, 2], cut))
                self._check_design(action, runs)
                for test, prediction in zip(action["tests"], action["forecast"], strict=True):
                    self.assertAlmostEqual(prediction, response(test, cut)[-1], places=10)

    def test_degenerate_signal_and_insufficient_budget(self):
        packet = {"track": "inquiry-2", "budget": 9, "passive": []}
        with self.assertRaisesRegex(ValueError, "identifiable"):
            solve(packet, lambda rows: {"y": [0.0] * len(rows)})
        packet["budget"] = 8
        with self.assertRaisesRegex(ValueError, "nine"):
            solve(packet, lambda rows: self.fail("No experiments should be spent"))
