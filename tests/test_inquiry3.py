"""Independent examples for the noisy relay operator and its grading contract."""

import hashlib
import json
import math
import unittest
from io import StringIO
from unittest.mock import Mock

from biotwinbench.challenge.inquiry import serve
from biotwinbench.challenge.inquiry3 import (
    Inquiry3,
    Inquiry4,
    _bracketed,
    _clean,
    _design,
    _observe,
    _states,
)
from biotwinbench.challenge.inquiry3_reference import solve


def _toy(**changes):
    return {
        "gate": 1,
        "dwell": 2,
        "on": 1024,
        "off": 512,
        "lags": [1, 2, 3],
        "modes": [0, 1, 2],
        "shift": 2,
        "branches": [[0] * 11 for _ in range(2)],
        **changes,
    }


def _gate(*ticks):
    return [[0, value / 4096, 0] for value in ticks]


def _zeros(length=16):
    return [[0, 0, 0] for _ in range(length)]


def _submission():
    return {
        "model": _toy(),
        "tests": [_zeros() for _ in range(4)],
        "forecast": [[-1.25] * 16 for _ in range(4)],
    }


class RelayTest(unittest.TestCase):
    def test_dwell_resets_and_both_cutoffs_are_inclusive(self):
        rows = _gate(1024, 1023, 1024, 1024, 0, -512, -511, -512, -512, 0)
        self.assertEqual(list(_states(_toy(), rows)), [0, 0, 0, 1, 1, 1, 1, 1, 0, 0])
        self.assertEqual(
            list(_states(_toy(dwell=1), rows)), [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        )
        self.assertEqual(_clean(_toy(), rows), [-1.25] * 3 + [1.25] * 5 + [-1.25] * 2)
        self.assertEqual(_clean(_toy(), _gate(1024)), [-1.25])

    def test_lags_left_padding_and_product_rotation(self):
        # Choose the gate so that no two consecutive rows reach the on threshold.
        rows = [
            [0.5, -0.5, 0.75],
            [-0.25, 1, -0.25],
            [1, 0.25, 0.5],
            [0, -0.75, 0.25],
            [0.75, 0, -0.5],
            [-1, 0.5, 1],
        ]
        # Hand-computed lag-1 sample, lag-2 average and lag-3 half-difference.
        filters = [
            [0.5, -0.5, 0],
            [0.5, -0.5, 0],
            [-0.25, -0.5, 0],
            [1, 0.25, 0],
            [0, 0.625, -0.5],
            [0.75, -0.25, 0.375],
        ]
        for j in range(3):
            model = _toy(gate=0)
            model["branches"][0][5 + j] = 0.5
            self.assertEqual(_clean(model, rows), [-1.25 + h[j] / 2 for h in filters])
        for shift, products in enumerate(
            ([-0.75, -0.125, 0.375], [0.25, 0.1875, 0.75], [-0.375, 0.375, -0.25])
        ):
            for j, product in enumerate(products):
                model = _toy(gate=0, shift=shift)
                model["branches"][0][8 + j] = 0.5
                self.assertEqual(_clean(model, rows)[-1], -1.25 + product / 2)

    def test_feedback_uses_clean_residual_across_switches(self):
        m = _toy(
            dwell=1, branches=[[1 / 8, 1 / 2] + [0] * 9, [-1 / 4, 1 / 4] + [0] * 9]
        )
        rows = _gate(0, 1024, 0, -512) + _zeros(12)
        expected = [-1.25 + 1 / 8, 1.25 - 7 / 32, 1.25 - 39 / 128, -1.25 - 7 / 256]
        self.assertEqual(_clean(m, rows)[:4], expected)
        rng = Mock()
        rng.randrange.return_value = 1
        rng.uniform.return_value = 0.002
        rng.choice.return_value = 0.09
        measured = _observe(m, rows, rng)
        for i, y in enumerate(expected):
            self.assertAlmostEqual(measured[i], y + 0.002 + (0.09 if i == 1 else 0))

    def test_threshold_pairs_require_new_inputs_and_separate_active_evidence(self):
        model = _toy()
        up = _zeros(14) + _gate(1024)
        down = _gate(1024, 1024) + _zeros(12) + _gate(-512)
        tests = [
            up + _gate(1024),
            up + _gate(1023),
            down + _gate(-512),
            down + _gate(-511),
        ]
        self.assertTrue(_design(model, tests, []))
        self.assertFalse(_design(model, tests, [tests[2]]))
        runs = [(x, []) for x in tests]
        self.assertTrue(_bracketed(model, runs))
        self.assertFalse(_bracketed(model, runs[:-1]))
        tests[1][0] = [0.5, 0, 0]
        self.assertFalse(_design(model, tests, []))
        # Only one legal neighbor at each limit.
        edge = _toy(on=1, off=2047)
        self.assertTrue(_bracketed(edge, [(_gate(1, 1, -2046, -2046), [])]))


class NoisyOperatorTest(unittest.TestCase):
    def test_repeatability_packet_integrity_and_defensive_copies(self):
        for seed in ("", " ", None, False):
            with self.assertRaises(ValueError):
                Inquiry3(seed)
        a, b = Inquiry3("repeat"), Inquiry3("repeat")
        packet = a.packet()
        self.assertEqual(packet, b.packet())
        self.assertNotEqual(
            packet["packet_id"], Inquiry3("other").packet()["packet_id"]
        )
        identifier = packet.pop("packet_id")
        raw = json.dumps(
            packet, separators=(",", ":"), sort_keys=True, ensure_ascii=False
        )
        self.assertEqual(identifier, hashlib.sha256(raw.encode()).hexdigest())
        packet["passive"][0]["x"][0] = 999
        packet["passive"][0]["y"].clear()
        rows = _zeros()
        reply = a.step({"run": rows})
        self.assertEqual(reply, b.step({"run": _zeros()}))
        rows[0][0] = 999
        reply["y"].clear()
        self.assertEqual(a.runs, b.runs)
        self.assertEqual(a.packet(), b.packet())
        self.assertEqual(a.step({"run": _zeros()}), b.step({"run": _zeros()}))
        self.assertNotEqual(a.runs[0][1], a.runs[1][1])

    def test_every_passive_and_active_trace_has_one_spike_and_preserves_sign(self):
        signs, positions = set(), set()
        for index in range(5):
            lab = Inquiry3(f"sensor/{index}")
            traces = [([p["x"]] * 16, p["y"]) for p in lab.packet()["passive"]]
            for _ in range(12):
                lab.step({"run": [[v, v, v] for v in [-1, -1, 1, 1] * 4]})
            for rows, readings in traces + lab.runs:
                clean = _clean(lab._model, rows)
                spikes = []
                for i, (reading, value) in enumerate(zip(readings, clean, strict=True)):
                    self.assertEqual(reading > 0, value > 0)
                    error = reading - value
                    if abs(error) > 0.003 + 1e-14:
                        self.assertAlmostEqual(abs(error), 0.09, delta=0.003 + 1e-14)
                        spikes.append(i)
                        signs.add(error > 0)
                self.assertEqual(len(spikes), 1)
                positions.update(spikes)
        self.assertEqual(signs, {True, False})
        self.assertGreater(len(positions), 1)

    def test_wire_rejects_bad_actions_without_spending_budget_or_noise(self):
        action = json.dumps({"run": _zeros()})
        bad = [
            "{",
            "null",
            '{"run": null, ' + action[1:],
            '{"run":[]}',
            '{"run":[],"x":0}',
        ]
        bad += [
            action.replace("0", token, 1) for token in ("true", "NaN", "1e500", "1.01")
        ]
        final = json.dumps({**_submission(), "model": {}})
        source = StringIO("\n".join([*bad, *([action] * 13), final, action]))
        sink = StringIO()
        self.assertEqual(serve("wire", source, sink, factory=Inquiry3), 1)
        replies = list(map(json.loads, sink.getvalue().splitlines()))
        lab = Inquiry3("wire")
        self.assertEqual(replies.pop(0), lab.packet())
        for _ in bad:
            self.assertEqual(replies.pop(0)["remaining"], 12)
        for _ in range(12):
            self.assertEqual(replies.pop(0), lab.step({"run": _zeros()}))
        exhausted, final_reply = replies
        self.assertEqual(exhausted["remaining"], 0)
        self.assertIn("error", exhausted)
        self.assertEqual(final_reply["runs"], 12)
        self.assertFalse(final_reply["passed"])

    def test_invalid_finals_end_episode(self):
        invalid_models = [
            {"gate": True},
            {"dwell": 3},
            {"on": 0},
            {"off": 2048},
            {"shift": 1.0},
            {"lags": [1, 2]},
            {"modes": [0, False, 2]},
            {"extra": 0},
            {"branches": [[0] * 11, [0.51] * 11]},
            {"branches": [[0] * 10] * 2},
        ]
        changes = [{"model": _toy(**fields)} for fields in invalid_models]
        changes += [
            {"tests": [_zeros()] * 3},
            {"tests": [_zeros(17)] * 4},
            {"forecast": [0] * 4},
            {"forecast": [[0] * 15] * 4},
        ]
        changes += [
            {"forecast": [[x] * 16] * 4} for x in (True, math.nan, math.inf, 10**500)
        ]
        for index, change in enumerate(changes):
            with self.subTest(case=index):
                lab = Inquiry3("invalid")
                result = lab.step({**_submission(), **change})
                self.assertFalse(result["passed"])
                self.assertIn("error", result)
                with self.assertRaisesRegex(ValueError, "closed"):
                    lab.step({"run": _zeros()})


class TestFalsification(unittest.TestCase):
    def test_exact_predictions_cannot_compensate_for_untested_inputs(self):
        for factory in (Inquiry3, Inquiry4):
            with self.subTest(track=factory.track):
                lab = factory("gate-only")
                action = solve(
                    lab.packet(), lambda rows, lab=lab: lab.step({"run": rows})
                )
                # Keep the threshold pairs intact. A lag or filter change on
                # either unused input now has no effect on any prediction.
                gate = lab._model["gate"]
                for rows in action["tests"]:
                    for row in rows:
                        for j in range(3):
                            if j != gate:
                                row[j] = 0
                action["model"] = lab._model
                action["forecast"] = [
                    _clean(lab._model, rows) for rows in action["tests"]
                ]
                result = lab.step(action)
                self.assertFalse(result["passed"])
                self.assertEqual(result["min_separation"], 0.0)
                self.assertEqual(
                    {name for name, ok in result["checks"].items() if not ok},
                    {"falsification"},
                )
                for metric in result["errors"].values():
                    self.assertEqual(metric, {"max": 0.0, "rmse": 0.0})


class NoisyGradingTest(unittest.TestCase):
    @staticmethod
    def _grade(target, delta, single):
        # Ground truth is a constant -1.25. Only the submitted model responds
        # to x0, with coefficient 0.5. A pulse of 2*delta induces error delta.
        lab = Inquiry3("grading")
        lab._model = _toy()
        lab._passive = [_zeros() for _ in range(4)]
        lab._hidden = [_zeros(32) for _ in range(8)]
        active = _zeros()
        submit = _submission()
        submit["model"]["branches"][0][2] = 0.5
        traces = {
            "observed": [active, *lab._passive],
            "prospective": submit["tests"],
            "generalization": lab._hidden,
        }
        if target == "forecast":
            for i in range(1 if single else 64):
                submit["forecast"][i // 16][i % 16] += delta
        else:
            rows = [row for trace in traces[target] for row in trace]
            for row in rows[:1] if single else rows:
                row[0] = 2 * delta
        lab.step({"run": active})
        return lab.step(submit)

    def test_each_metric_checks_pooled_rmse_and_peak_separately(self):
        lengths = {
            "forecast": 64,
            "observed": 80,
            "prospective": 64,
            "generalization": 256,
        }
        for target, count in lengths.items():
            # Small constant error passes, larger sustained error exceeds RMSE
            # alone, and an isolated large deviation exceeds only the peak.
            for delta, single, passes in (
                (1 / 128, False, True),
                (1 / 64, False, False),
                (1 / 16, True, False),
            ):
                with self.subTest(target=target, delta=delta):
                    report = self._grade(target, delta, single)
                    for name in lengths:
                        error = delta if name == target else 0
                        expected_rmse = error / math.sqrt(count) if single else error
                        self.assertAlmostEqual(
                            report["errors"][name]["rmse"], expected_rmse
                        )
                        self.assertEqual(report["errors"][name]["max"], error)
                        self.assertEqual(
                            report["checks"][name], name != target or passes
                        )

    def test_noisy_observations_are_graded_against_clean_outputs(self):
        lab = Inquiry3("clean")
        lab.step({"run": _zeros()})
        submit = {**_submission(), "model": lab._model}
        submit["forecast"] = [_clean(lab._model, rows) for rows in submit["tests"]]
        result = lab.step(submit)
        for name, metric in result["errors"].items():
            self.assertTrue(result["checks"][name])
            self.assertEqual(metric, {"max": 0.0, "rmse": 0.0})
        self.assertFalse(result["checks"]["design"])
        self.assertFalse(result["checks"]["bracket"])
        self.assertFalse(result["checks"]["falsification"])
        self.assertFalse(result["passed"])

    def test_extreme_finite_forecast_returns_serializable_failure(self):
        submit = _submission()
        submit["forecast"][0] = [1e308, -1e308] * 8
        result = Inquiry3("overflow").step(submit)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["forecast"])
        self.assertEqual(result["errors"]["forecast"], {"rmse": 5e307, "max": 1e308})
        json.dumps(result, allow_nan=False)
