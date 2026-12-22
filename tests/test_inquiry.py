"""Operator boundaries and end-to-end CLI tests for discovery and the paired simulation."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from biotwinbench.challenge.inquiry import Inquiry, _rollout, serve
from biotwinbench.challenge.inquiry2 import Inquiry2
from biotwinbench.challenge.inquiry3 import Inquiry3, _clean
from biotwinbench.challenge.inquiry_audit import TRACKS, reference
from biotwinbench.cli import main

# The first four protocols share 16-step continuous inputs and coefficient
# submissions. The discrete protocol has its own shape checks in test_inquiry5.
CONTINUOUS = [TRACKS[f"inquiry-{i}"] for i in range(1, 5)]


class TestInquiry(unittest.TestCase):
    def test_protocol_limits_and_mutability(self):
        for factory, _ in CONTINUOUS:
            lab = factory("edge")
            packet = lab.packet()
            packet["passive"][0]["x"][0] = 99
            self.assertNotEqual(packet, lab.packet())
            run = [[0, 0, 0] for _ in range(16)]
            for bad in [True, 2, float("nan"), float("-inf"), 10**400, "1", None]:
                run[0][0] = bad
                with self.assertRaises(ValueError):
                    lab.step({"run": run})
            run[0][0] = 0
            for bad in [None, [], {}, {"run": run, "x": 1}, {"run": run[:-1]}]:
                with self.assertRaises(ValueError):
                    lab.step(bad)
            self.assertEqual(lab.runs, [])
            result = lab.step({"run": run})
            run[0][0] = 1
            result["y"][0] = 99
            self.assertEqual(lab.runs[0][0][0][0], 0)
            self.assertNotEqual(lab.runs[0][1][0], 99)
            for i in range(1, lab.budget):
                self.assertEqual(lab.step({"run": run})["id"], i)
            with self.assertRaises(ValueError):
                lab.step({"run": run})

    def test_protocol_duplicate_fields_and_closure(self):
        for factory, _ in TRACKS.values():
            action = (
                {"model": {}, "tests": [], "forecast": []}
                if factory is not Inquiry
                else {"model": {}, "explanation": "x", "witness": []}
            )
            buf = io.StringIO()
            run = json.dumps([[0] * 3] * 16)
            terminal = json.dumps(action)
            source = io.StringIO(
                f'{{"run":[],"run":{run}}}\n?\n{terminal}\n{terminal}\n'
            )
            self.assertEqual(serve("example", source, buf, factory=factory), 1)
            packet, duplicate, malformed, rejected = map(
                json.loads, buf.getvalue().splitlines()
            )
            self.assertEqual(duplicate["remaining"], packet["budget"])
            self.assertEqual(duplicate, malformed)
            self.assertFalse(rejected["passed"])
            self.assertEqual(rejected["runs"], 0)

    def test_passive_equivalence(self):
        for factory, _ in CONTINUOUS:
            lab = factory("memory")
            m = lab._model
            rival = (
                {**m, "lag": m["lag"] % 3 + 1}
                if factory is Inquiry
                else {**m, "lags": [v % 3 + 1 for v in m["lags"]]}
            )
            predict = _clean if isinstance(lab, Inquiry3) else _rollout
            for x in lab._passive:
                self.assertEqual(predict(m, x), predict(rival, x))
            self.assertNotEqual(
                predict(m, lab._hidden[0]), predict(rival, lab._hidden[0])
            )

    def test_invalid_final_is_terminal(self):
        for factory, solve in CONTINUOUS:
            base = factory("malformed")
            answer = reference(base, solve)
            for field, value in [
                ("gate", False),
                ("branches", []),
                ("extra", None),
                ("lags", [True, 1, 2]),
                ("cut", 2048),
            ]:
                lab = deepcopy(base)
                action = deepcopy(answer)
                action["model"][field] = value
                self.assertFalse(lab.step(action)["passed"])
                with self.assertRaises(ValueError):
                    lab.step(answer)
            for v in [-1, True, float("nan"), 10**400]:
                action = deepcopy(answer)
                action["model"]["branches"][0][-1] = v
                self.assertFalse(deepcopy(base).step(action)["passed"])
            if factory is Inquiry:
                for ids in [[False, 7], [-1, 0], [1, 1], [0, 8]]:
                    self.assertFalse(
                        deepcopy(base).step({**answer, "witness": ids})["passed"]
                    )
            else:
                for p in [True, 10**400, "0", float("nan")]:
                    self.assertFalse(
                        deepcopy(base).step({**answer, "forecast": [p] * 3})["passed"]
                    )

    def test_prospective_requirements(self):
        lab = Inquiry2("design")
        action = reference(lab, TRACKS["inquiry-2"][1])
        for i in range(3):
            changed = deepcopy(action)
            changed["tests"][i][-1][0] += 1e-12
            self.assertFalse(deepcopy(lab).step(changed)["checks"]["design"])
        prior = deepcopy(lab)
        prior.runs = prior.runs[:6]
        self.assertFalse(prior.step(action)["checks"]["bracket"])
        repeated = deepcopy(lab)
        repeated.runs.pop(0)
        repeated.step({"run": action["tests"][0]})
        self.assertFalse(repeated.step(action)["checks"]["design"])
        lie = deepcopy(action)
        lie["forecast"][0] += 0.1
        checks = deepcopy(lab).step(lie)["checks"]
        self.assertFalse(checks["forecast"])
        self.assertTrue(checks["generalization"])
        self.assertTrue(lab.step(action)["passed"])

    def test_operator_seed_file_and_cli_replay(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "private"
            seed = "3f61" * 16
            path.write_text(seed + "\n")
            for track, (factory, solve) in TRACKS.items():
                lab = factory(seed)
                answer = reference(lab, solve)
                actions = [{"run": x} for x, _ in lab.runs] + [answer]
                stream = io.StringIO("".join(json.dumps(a) + "\n" for a in actions))
                out = io.StringIO()
                with patch("sys.stdin", stream), redirect_stdout(out):
                    self.assertEqual(
                        main(["inquiry", "--seed-file", str(path), "--track", track]), 0
                    )
                self.assertNotIn(seed, out.getvalue())
                packet, *responses = map(json.loads, out.getvalue().splitlines())
                self.assertEqual(packet, lab.packet())
                self.assertEqual(responses[-1], lab.step(answer))
                self.assertTrue(responses[-1]["passed"])

    def test_default_adult_protocol(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["simulate", "--engine", "human_body"]), 0)
        self.assertEqual(json.loads(out.getvalue())["protocol"], "wildtype_human_aging")

    def test_life_course_cli(self):
        for args, key in [
            ([], "summary"),
            (["--full"], "arms"),
            (["--cohort", "1"], "pairs"),
        ]:
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["life-course", "--seed", "12", *args]), 0)
            data = json.loads(out.getvalue())
            self.assertIn(key, data)
            self.assertEqual("arms" in data, "--full" in args)
