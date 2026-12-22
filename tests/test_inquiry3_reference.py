"""Verify noisy inquiry-3 and inquiry-4 recovery using only public observations."""

import json
import unittest
from random import Random

from biotwinbench.challenge.inquiry3 import Inquiry3, Inquiry4
from biotwinbench.challenge.inquiry3_reference import solve

_TRACKS = ((Inquiry3, 12), (Inquiry4, 8))


def _wire(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _states(rows, gate, dwell, on, off):
    # Direct window comparisons, independent of the reference counters.
    states = []
    active = False
    for end in range(1, len(rows) + 1):
        if end >= dwell:
            window = [x[gate] * 4096 for x in rows[end - dwell:end]]
            if min(window) >= on:
                active = True
            if max(window) <= -off:
                active = False
        states.append(active)
    return states


def _signal(rows, dwell, on, off):
    """An independent clean fixture using delays 3, 1, 2 and shift 2."""
    observations = []
    u = 0.0
    for i, active in enumerate(_states(rows, 2, dwell, on, off)):
        a, b, c = rows[i]
        x = rows[max(i - 3, 0)][0]
        y = (rows[max(i - 1, 0)][1] + rows[max(i - 2, 0)][1]) / 2
        z = (rows[max(i - 2, 0)][2] - rows[max(i - 3, 0)][2]) / 2
        sign = 1 if active else -1
        u = (0.02 * sign + 0.17 * u + 0.05 * a * sign - 0.06 * b + 0.04 * c
             + 0.1 * x - 0.09 * y * sign + 0.08 * z
             + 0.06 * a * z - 0.05 * b * x + 0.05 * c * y * sign)
        observations.append(1.25 * sign + u)
    return observations


class Inquiry3ReferenceTest(unittest.TestCase):
    def test_public_calibration(self):
        for factory, budget in _TRACKS:
            with self.subTest(track=factory.track):
                self._check_calibration(factory, budget)

    def _check_calibration(self, factory, budget):
        controls = set()
        for seed in range(50):
            with self.subTest(seed=seed):
                lab = factory(f"calibration-{seed}")
                packet = _wire(lab.packet())
                if factory is Inquiry4:
                    self.assertEqual([trace["x"] for trace in packet["passive"]], [[0, 0, 0]] * 4)

                def experiment(rows, lab=lab):
                    return _wire(lab.step(_wire({"run": rows})))

                action = _wire(solve(packet, experiment))
                answer = lab.step(action)
                self.assertTrue(answer["passed"], answer)
                self.assertEqual(answer["runs"], budget)
                self.assertGreaterEqual(answer["min_separation"], 0.025)
                for metrics in answer["errors"].values():
                    self.assertLessEqual(metrics["rmse"], 0.012)
                    self.assertLessEqual(metrics["max"], 0.055)
                controls.add((action["model"]["gate"], action["model"]["dwell"]))
        self.assertEqual(controls, {(gate, d) for gate in range(3) for d in (1, 2)})

    def test_variable_spikes_can_contaminate_informative_rows(self):
        for seed in ("stress-258", "stress-633", "additional-285"):
            with self.subTest(seed=seed):
                lab = Inquiry4(seed)
                action = solve(lab.packet(), lambda rows, lab=lab: lab.step({"run": rows}))
                answer = lab.step(action)
                self.assertTrue(answer["passed"], answer)

    def test_extreme_thresholds_and_spikes_at_run_boundaries(self):
        for factory, budget in _TRACKS:
            for on, off in ((1, 2047), (2047, 1), (111, 111)):
                for dwell in (1, 2):
                    with self.subTest(track=factory.track, on=on, off=off, dwell=dwell):
                        self._check_fixture(factory.track, budget, dwell, on, off)

    def _check_fixture(self, track, budget, dwell, on, off):
        rng = Random(4231)
        runs = []
        noise = 0.003 if track == "inquiry-3" else 0.006

        def experiment(rows):
            values = _signal(rows, dwell, on, off)
            values = [y + rng.uniform(-noise, noise) for y in values]
            spike = 0.09 if track == "inquiry-3" else (0.025, 0.08)[len(runs) // 2 % 2]
            if len(runs) % 2:
                values[0] += spike
            else:
                values[-1] -= spike
            runs.append(_wire(rows))
            return {"y": values}

        action = solve({"track": track, "budget": budget}, experiment)
        self.assertEqual(len(runs), budget)
        model = action["model"]
        self.assertEqual([model[k] for k in ("gate", "dwell", "on", "off")], [2, dwell, on, off])
        self.assertEqual((model["lags"], model["modes"], model["shift"]), ([3, 1, 2], [0, 1, 2], 2))
        for a, b in ((on - 1, off), (on + 1, off), (on, off - 1), (on, off + 1)):
            if 1 <= a <= 2047 and 1 <= b <= 2047:
                self.assertTrue(any(_states(x, 2, dwell, on, off) != _states(x, 2, dwell, a, b) for x in runs))
        self.assertEqual(len(action["tests"]), 4)
        for rows, forecast, active in zip(action["tests"], action["forecast"], [True, False, False, True], strict=True):
            self.assertNotIn(rows, runs)
            clean = _signal(rows, dwell, on, off)
            self.assertEqual(clean[-1] > 0, active)
            self.assertLess(max(abs(a - b) for a, b in zip(clean, forecast, strict=True)), 0.01)

    def test_short_budget_rejected_before_first_run(self):
        for factory, budget in _TRACKS:
            with self.subTest(track=factory.track), self.assertRaisesRegex(ValueError, str(budget)):
                solve({"track": factory.track, "budget": budget - 1}, lambda rows: self.fail("Unexpected experiment"))
