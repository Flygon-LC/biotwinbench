"""Checks for the optional inference stress protocols."""

import io
import json
import math
import unittest

from biotwinbench.discovery import inference_stress as stress
from biotwinbench.discovery.scoring import METRICS


class StressTests(unittest.TestCase):
    def test_realizations(self):
        for key in stress.SUITES:
            for i in range(30):
                with self.subTest(suite=key, index=i):
                    p, g = json.loads(json.dumps(stress.make(key, i, 75), allow_nan=False))
                    self.assertEqual(p["protocol"], "stress-1")
                    self.assertFalse(p.keys() & {"seed", "reference", "baseline", "mix", "iid", "curve"})
                    result = stress.evaluate(p, g, g["reference"])
                    self.assertEqual(result, dict.fromkeys(METRICS[key], 1.0))
                    naive = stress.evaluate(p, g, g["baseline"])
                    self.assertEqual(naive["prediction"], 0.0)
                    self.assertEqual(naive["generalization"], 0.0)
                    with self.assertRaises(ValueError):
                        stress.evaluate(p, g, {})
                    if key == "blackbox":
                        # Only the simulator state is present. No oracle or labels.
                        session = stress.Session(p, {"curve": g["curve"], "mix": g["mix"]})
                        answer = stress.identify(p, session.step)
                        self.assertGreater(min(stress.evaluate(p, g, answer).values()), 0.99999)
            self.assertEqual(stress.make(key, 3, 11), stress.make(key, 3, 11))
            self.assertNotEqual(stress.make(key, 3, 11)[0], stress.make(key, 3, 12)[0])

    def test_dynamic_stream(self):
        p, g = stress.make("blackbox", 24, 5)
        session = stress.Session(p, g)
        original = session.state
        q = p["example_probe"]["probe"]
        for bad in (
            {"command": False},
            {"controls": []},
            {"command": -1},
            {"controls": [math.nan] * p["width"]},
            {"controls": ["0"] * p["width"]},
        ):
            with self.assertRaises(ValueError):
                session.step({"probe": {**q, **bad}})
        self.assertEqual(session.state, original)
        self.assertFalse(session.actions)
        # Equal controls remove the mixture, but channel-specific probes reveal memory.
        shared = [0.25] * p["width"]
        y1 = session.step({"probe": {"command": 0, "controls": shared}})["response"]
        y2 = session.step({"probe": {"command": 1, "controls": shared}})["response"]
        self.assertAlmostEqual(y1, y2)
        self.assertAlmostEqual(session.state, p["memory"] ** 2 * original + 1 - p["memory"])
        for _ in range(p["budget"] - 2):
            session.step(p["example_probe"])
        with self.assertRaisesRegex(ValueError, "exhausted"):
            session.step(p["example_probe"])
        final = {k: g["reference"][k] for k in ("mix", "predictions")}
        with self.assertRaises(ValueError):
            session.step({"submit": {**final, "mix": final["mix"][:-1]}})
        answer = session.step({"submit": final})["answer"]
        self.assertEqual(stress.evaluate(p, g, answer)["efficiency"], 0)
        with self.assertRaises(ValueError):
            session.step({"submit": final})

    def test_wire_protocol(self):
        p, g = stress.make("blackbox", 0, 57)
        expected = g["reference"]
        actions = [{"probe": q} for q in expected["probes"]]
        actions.append({"submit": {k: expected[k] for k in ("mix", "predictions")}})
        inp = io.StringIO('{"probe":1,"probe":2}\n' + "\n".join(map(json.dumps, actions)))
        out = io.StringIO()
        self.assertEqual(stress.play(p, g, inp, out), expected)
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertIn("error", events[1])
        self.assertEqual(events[2]["remaining"], p["budget"] - 1)
        self.assertEqual(events[-1]["answer"], expected)

    def test_nested_interpreter(self):
        term = {"op": "wave", "args": [2, 0, 1], "gain": -0.5, "coef": 2}
        model = {"bias": -1, "terms": [term]}
        self.assertAlmostEqual(stress._compile(model, 3)([2.0, 0.2, 1.5]), -1 + 2 * math.sin(0.1))
        for invalid in (
            {"op": "exec"},
            {"args": [2, 0, 2]},
            {"args": [1, -1, 0]},
            {"args": [2, 0, True]},
            {"gain": 0.75},
            {"coef": math.inf},
            {"code": "x"},
        ):
            with self.assertRaises(ValueError):
                stress._compile({**model, "terms": [{**term, **invalid}]}, 3)
        with self.assertRaises(ValueError):
            stress._compile({"bias": 0.0, "terms": [term] * 17}, 3)

    def test_public_theory_recovery(self):
        p, g = stress.make("theory", 1, 181)
        answer = stress.symbolic(p)
        result = stress.evaluate(p, g, answer)
        for key in ("prediction", "generalization", "discovery"):
            self.assertGreater(result[key], 0.98)
