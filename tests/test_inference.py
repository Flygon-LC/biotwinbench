"""Independent checks for the three inference suites and JSONL protocol."""

import copy
import io
import json
import math
import unittest

from biotwinbench.discovery import inference, inference_theory
from biotwinbench.discovery.scoring import METRICS


class InferenceTests(unittest.TestCase):
    def test_all_designs_round_trip_and_holdout(self):
        for suite in inference.SUITES:
            for index in range(30):
                with self.subTest(suite=suite, index=index):
                    p, g = json.loads(json.dumps(inference.make(suite, index, 181), allow_nan=False))
                    self.assertFalse(set(p) & {"reference", "baseline", "seed", "mix", "states", "shifted"})
                    oracle = inference.evaluate(p, g, g["reference"])
                    self.assertEqual(oracle, dict.fromkeys(METRICS[suite], 1.0))
                    naive = inference.evaluate(p, g, g["baseline"])
                    self.assertLess(sum(naive.values()) / len(naive), 0.5)
                    with self.assertRaises(ValueError):
                        inference.evaluate(p, g, {})
                    if suite != "theory":
                        # Deliberately remove the hidden answer from the simulator.
                        observable = {k: v for k, v in g.items() if k not in {"reference", "baseline"}}
                        answer = inference.policy(p, observable)
                        result = inference.evaluate(p, g, answer)
                        self.assertGreater(min(result.values()), 0.999)
            self.assertEqual(inference.make(suite, 10, 3), inference.make(suite, 10, 3))
            self.assertNotEqual(inference.make(suite, 10, 3)[0], inference.make(suite, 10, 4)[0])
            for bad in (-1, 30, True, 1.5):
                with self.assertRaises(ValueError):
                    inference.make(suite, bad, 0)

    def test_coincident_channels_need_probes(self):
        p, g = inference.make("blackbox", 26, 0)
        alt = copy.deepcopy(g)
        alt["mix"].reverse()
        self.assertNotEqual(alt["mix"], g["mix"])
        for i, x, y in p["history"]:
            # Two causal worlds agree on every passive observation.
            self.assertAlmostEqual(inference._response(alt, i, [x] * p["width"]), y, places=7)
        a = inference.Session(p, g)
        b = inference.Session(p, alt)
        column = next(i for i, w in enumerate(alt["mix"]) if w != g["mix"][i])
        q = {"probe": {"context": 0, "controls": [int(i == column) for i in range(p["width"])]}}
        self.assertNotEqual(a.step(q), b.step(q))
        for bad in (False, -3, math.nan, math.inf, 10**600):
            invalid = copy.deepcopy(q)
            invalid["probe"]["controls"][0] = bad
            with self.assertRaises(ValueError):
                a.step(invalid)
        self.assertEqual(len(a.actions), 1)
        for _ in range(p["budget"] - 1):
            a.step(q)
        with self.assertRaises(ValueError):
            a.step(q)
        final = a.step({"submit": {k: g["reference"][k] for k in ("mix", "predictions")}})["answer"]
        self.assertEqual(inference.evaluate(p, g, final)["efficiency"], 0)
        with self.assertRaises(ValueError):
            a.step(q)
        with self.assertRaises(ValueError):
            inference.evaluate(p, g, {**final, "probes": final["probes"] + [q["probe"]]})

    def test_horizon_budget_and_delayed_arrivals(self):
        for i, horizon in ((0, 50), (10, 100), (20, 200)):
            p, g = inference.make("marathon", i, 33)
            self.assertEqual(p["horizon"], horizon)
            session = inference.Session(p, g)
            for action in ({"state": -1}, {"sensor": True}, {"note": " "}, {"prediction": math.nan}):
                with self.assertRaises(ValueError):
                    session.step({**g["baseline"]["actions"][0], **action})
            self.assertEqual((session.actions, session.spent), ([], 0))
            planned = g["reference"]["actions"]
            for tick, action in enumerate(planned):
                reply = session.step(action)
                for obs in reply["observations"]:
                    epoch = next(e for e in p["epochs"] if e["start"] <= obs["source"] < e["end"])
                    sensor = epoch["sensors"][obs["sensor"]]
                    self.assertEqual(obs["source"] + sensor["delay"], tick + 1)
            self.assertTrue(session.done)
            self.assertEqual(session.spent, p["efficient_spend"])
            self.assertEqual(reply["answer"], g["reference"])
            with self.assertRaises(ValueError):
                session.step(planned[-1])
            with self.assertRaises(ValueError):
                inference.evaluate(p, g, {"actions": planned[:-1]})
            with self.assertRaisesRegex(ValueError, "budget"):
                inference.evaluate(p, g, {"actions": [{**a, "sensor": 0} for a in planned]})

    def test_planning_depends_on_released_information(self):
        p, g = inference.make("marathon", 29, 924)
        actions = [{**a, "sensor": None} for a in g["reference"]["actions"]]
        result = inference.evaluate(p, g, {"actions": actions})
        self.assertEqual(result["planning"], 0)
        self.assertEqual(result["prediction"], 1)
        # A shuffled world requires a different branch after the first test.
        alternate = copy.deepcopy(g)
        first = p["epochs"][0]["sensors"][actions_index(g, 0)]
        bit = first["mapping"][g["states"][0]]
        alternate["states"][0] = first["mapping"].index(1 - bit)
        alternate_answer = inference.policy(p, alternate)
        second = first["delay"]
        self.assertNotEqual(alternate_answer["actions"][second]["sensor"], actions_index(g, second))

    def test_dsl_closed_and_bounded(self):
        term = {"op": "triple", "args": [0, 1, 2], "coef": 2}
        model = {"bias": 3, "terms": [term]}
        self.assertEqual(inference_theory.compile_model(model, 3)([1, 2, 3]), 15)
        for replacement in (
            {"op": "__import__"},
            {"op": []},
            {"args": [0, 1, -1]},
            {"args": [0, 1, 3]},
            {"args": [False, 1, 2]},
            {"args": [1]},
            {"coef": math.nan},
            {"coef": False},
            {"coef": 10**600},
            {"extra": 1},
        ):
            with self.assertRaises(ValueError):
                inference_theory.compile_model({**model, "terms": [{**term, **replacement}]}, 3)
        with self.assertRaises(ValueError):
            inference_theory.compile_model({**model, "terms": [term] * 17}, 3)
        p, g = inference.make("theory", 25, 999)
        longer = copy.deepcopy(g["reference"])
        longer["model"]["terms"].append({**term, "coef": 0.0})
        scores = inference.evaluate(p, g, longer)
        self.assertEqual(scores["generalization"], 1)
        self.assertLess(scores["efficiency"], 1)
        other = inference.make("theory", 25, 23)[1]["reference"]
        self.assertLess(inference.evaluate(p, g, other)["generalization"], 0.8)

    def test_public_controls(self):
        from biotwinbench.discovery.inference_controls import check

        results = check(181, [1, 11, 21])
        for control in ("blackbox/no_probes", "marathon/fixed_schedule", "theory/linear_ridge"):
            self.assertEqual(results[control]["passed"], 0)
        for control in ("blackbox/one_hot", "marathon/adaptive"):
            self.assertEqual(results[control]["passed"], 3)

    def test_jsonl_failures_and_replay(self):
        for suite in ("blackbox", "marathon"):
            p, g = inference.make(suite, 9, 55)
            answer = g["reference"]
            if suite == "blackbox":
                stream = [{"probe": x} for x in answer["probes"]]
                stream.append({"submit": {k: answer[k] for k in ("mix", "predictions")}})
            else:
                stream = answer["actions"]
            malformed = '{"a":1,"a":2}\n{\n' + "x" * 66000 + "\n"
            inp = io.StringIO(malformed + "\n".join(json.dumps(x) for x in stream))
            out = io.StringIO()
            self.assertEqual(inference.play(p, g, inp, out), answer)
            rows = list(map(json.loads, out.getvalue().splitlines()))
            self.assertTrue(all("error" in r for r in rows[1:4]))
            self.assertEqual(rows[-1]["answer"], answer)
            with self.assertRaises(ValueError):
                inference.play(p, g, io.StringIO(""), io.StringIO())


def actions_index(gold, tick):
    return gold["reference"]["actions"][tick]["sensor"]
