"""Reference recovery through the contestant's public JSON interface."""

import json
import unittest
from itertools import product

from biotwinbench.challenge.inquiry import Inquiry
from biotwinbench.challenge.inquiry_reference import fit_models, solve


def _wire(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


class InquiryReferenceTest(unittest.TestCase):
    def test_calibration_recovers_all_gates_and_lags(self):
        mechanisms = set()
        for seed in range(50):
            with self.subTest(seed=seed):
                lab = Inquiry(f"calibration/{seed}")
                packet = _wire(lab.packet())
                runs = []

                def experiment(rows, lab=lab, runs=runs):
                    response = _wire(lab.step(_wire({"run": rows})))
                    runs.append((rows, response["y"]))
                    return response

                action = _wire(solve(packet, experiment))
                result = lab.step(action)
                self.assertTrue(result["passed"], result)
                self.assertLess(result["observed_max_error"], 1e-10)
                self.assertLess(result["hidden_max_error"], 1e-10)
                mechanisms.add((action["model"]["gate"], action["model"]["lag"]))
                self.assertEqual(len(runs), packet["budget"])
                i, j = action["witness"]
                self.assertEqual(j, len(runs) - 1)
                (a, u), (b, v) = runs[i], runs[j]
                self.assertEqual((a[0], a[-1]), (b[0], b[-1]))
                self.assertEqual(sorted(a), sorted(b))
                self.assertNotEqual(a, b)
                self.assertGreaterEqual(abs(u[-1] - v[-1]), 0.02)
        self.assertEqual(mechanisms, set(product(range(3), range(1, 4))))

    def test_passive_observations_alone_are_rank_deficient(self):
        packet = Inquiry("passive").packet()
        passive = [([p["x"]] * len(p["y"]), p["y"]) for p in packet["passive"]]
        self.assertEqual(fit_models(passive), [])

    def test_unobservable_gate_rejected(self):
        # A gate-independent law gives full rank in each branch but leaves
        # the three candidate gate indices observationally equivalent.
        runs = []

        def experiment(rows):
            y = 0.0
            ys = []
            for t, (a, b, _) in enumerate(rows):
                old = rows[max(t - 2, 0)][2]
                y = (0.2 + 0.35 * a + 0.4 * old + b * old + 0.1 * y) / (1 + b * b)
                ys.append(y)
            runs.append((rows, ys))
            return {"id": len(runs) - 1, "y": ys}

        packet = {"track": "inquiry-1", "budget": 8, "passive": []}
        with self.assertRaisesRegex(ValueError, "found 3"):
            solve(packet, experiment)
        self.assertEqual(len(runs), 7)
        models = fit_models(runs)
        self.assertEqual({(m["gate"], m["lag"]) for m in models}, {(0, 2), (1, 2), (2, 2)})

    def test_inadequate_budget_detected_before_first_query(self):
        packet = Inquiry("budget").packet()
        packet["budget"] -= 1
        with self.assertRaisesRegex(ValueError, "eight"):
            solve(packet, lambda rows: self.fail("Insufficient budget should not spend a run"))
