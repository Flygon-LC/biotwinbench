"""Protocol, identifiability and grading checks for the finite-state inquiry."""

import hashlib
import json
import subprocess
import sys
import unittest
from io import StringIO
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

from biotwinbench.challenge.inquiry import serve
from biotwinbench.challenge.inquiry5 import Inquiry5
from biotwinbench.challenge.inquiry5_format import preflight
from biotwinbench.challenge.inquiry5_reference import solve
from biotwinbench.challenge.inquiry_replay import replay


def _wire(value):
    return json.loads(json.dumps(value, allow_nan=False))


class DeviceTest(unittest.TestCase):
    def test_generator_reachability_and_display_signatures(self):
        sizes = set()
        for i in range(24):
            lab = Inquiry5(f"graph-{i}")
            packet = lab.packet()
            bits, rows = lab._model["bits"], lab._model["next"]
            n = packet["states"]
            sizes.add(n)
            self.assertEqual(packet["initial"], bits[0])
            self.assertEqual(len(bits), n)
            self.assertEqual(len(rows), n)
            for start in range(n):
                reached = {start}
                for _ in range(8 if start == 0 else n - 1):
                    reached.update({t for s in reached for t in rows[s]})
                self.assertEqual(reached, set(range(n)))
            # Compare each state's display immediately and after every one- and two-letter word.
            short = [(bits[s], *(bits[t] for t in rows[s])) for s in range(n)]
            long = [short[s] + tuple(bits[u] for t in rows[s] for u in rows[t])
                    for s in range(n)]
            self.assertLess(len(set(short)), n)
            self.assertEqual(len(set(long)), n)
        self.assertEqual(sizes, {9, 10, 11, 12})

    def test_packet_and_stored_runs_are_stable(self):
        for seed in (None, False, "", " "):
            with self.assertRaises(ValueError):
                Inquiry5(seed)
        lab = Inquiry5("repeat")
        packet = lab.packet()
        self.assertEqual(packet, Inquiry5("repeat").packet())
        self.assertNotEqual(packet["packet_id"], Inquiry5("other").packet()["packet_id"])
        identifier = packet.pop("packet_id")
        raw = json.dumps(packet, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
        self.assertEqual(identifier, hashlib.sha256(raw.encode()).hexdigest())
        word = [0, 2]
        response = lab.step({"run": word})
        stored = (word[:], response["y"][:])
        word.clear()
        response["y"].clear()
        self.assertEqual(lab.runs, [stored])
        self.assertEqual(lab.packet()["packet_id"], identifier)

    def test_bad_requests_do_not_spend_runs_or_shift_dropouts(self):
        bad = [
            "{", "null", '{"run":[0,1],"run":[0,1]}', '{"run":[0,1],"x":1}',
            '{"model":{},"tests":[]}', '{"run":[1,NaN]}',
        ]
        bad.extend(json.dumps({"run": word}) for word in (
            None, "01", [1], [0] * 13, [False, 1], [1.0, 2], [0, -1], [3, 0], [0, 10**500],
        ))
        words = [[0, 1], [0, 1, 2] * 4] * 60
        actions = [json.dumps({"run": word}) for word in words]
        final = '{"model":null,"tests":[],"forecast":[]}'
        source = StringIO("\n".join([*bad, *actions, actions[0], final, actions[0]]))
        sink = StringIO()
        self.assertEqual(serve("sensor", source, sink, factory=Inquiry5), 1)
        replies = list(map(json.loads, sink.getvalue().splitlines()))
        clean = Inquiry5("sensor")
        self.assertEqual(replies.pop(0), clean.packet())
        for _ in bad:
            error = replies.pop(0)
            self.assertIn("error", error)
            self.assertEqual(error["remaining"], 120)
        positions = {2: set(), 12: set()}
        for i, word in enumerate(words):
            reply = replies.pop(0)
            self.assertEqual(reply, clean.step({"run": word}))
            self.assertEqual((reply["id"], reply["remaining"]), (i, 119 - i))
            self.assertEqual(reply["y"].count(None), 1)
            positions[len(word)].add(reply["y"].index(None))
            state = 0
            for a, measured in zip(word, reply["y"], strict=True):
                state = clean._model["next"][state][a]
                if measured is not None:
                    self.assertIs(type(measured), int)
                    self.assertEqual(measured, clean._model["bits"][state])
        for length, observed in positions.items():
            self.assertEqual(observed, set(range(length)))
        exhausted, result = replies
        self.assertIn("error", exhausted)
        self.assertEqual(exhausted["remaining"], 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["runs"], 120)

    def test_retired_packet_changes_only_the_instructions(self):
        lab = Inquiry5("packet-revision")
        current, pilot = lab.packet(), lab.packet(pilot=True)
        self.assertNotEqual(current.pop("packet_id"), pilot.pop("packet_id"))
        self.assertIn("five checks", current.pop("instructions"))
        self.assertNotIn("five checks", pilot.pop("instructions"))
        self.assertEqual(current, pilot)

    def test_format_only_preflight_is_portable(self):
        packet = _episode().packet()
        action = _submission()
        action["forecast"][0][0] ^= 1  # No grading or access to truth.
        preflight(packet, action)
        with self.assertRaisesRegex(ValueError, "Packet ID"):
            preflight({**packet, "states": 12}, action)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = Path(__file__).resolve().parents[1] / "biotwinbench/challenge/inquiry5_format.py"
            (root / "check.py").write_bytes(script.read_bytes())
            (root / "packet").write_text(json.dumps(packet))

            def run(text):
                (root / "submission").write_text(text)
                return subprocess.run(
                    [sys.executable, "-I", "check.py", "packet", "submission"],
                    cwd=root, capture_output=True, text=True, check=False,
                )

            self.assertEqual(run(json.dumps(action)).returncode, 0)
            self.assertIn("Duplicate", run('{"model":0,"model":1}').stderr)
            action["model"]["bits"].append(0)
            failed = run(json.dumps(action))
            self.assertEqual(failed.returncode, 2)
            self.assertIn("Expected 9 integer display bits", failed.stderr)

    def test_long_access_paths_and_rarely_visited_states(self):
        # Originally hit the horizon limit and the budget limit respectively.
        for seed in ("rev-3129", "rev-2070"):
            with self.subTest(seed=seed):
                lab = Inquiry5(seed)
                final = solve(lab.packet(), lambda w, lab=lab: lab.step({"run": w}))
                self.assertTrue(lab.step(final)["passed"])

    def test_public_solution_survives_wire_and_replay(self):
        seed = "graph-0"
        lab = Inquiry5(seed)
        packet = _wire(lab.packet())
        log = []

        def submit(action):
            action = _wire(action)
            result = _wire(lab.step(action))
            log.append({"action": action, "result": result})
            return result

        final = solve(packet, lambda word: submit({"run": word}))
        result = submit(final)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["visited_edges"], 3 * packet["states"])
        self.assertEqual(result["undetected_alternatives"], 0)
        source = StringIO("\n".join(json.dumps(entry["action"]) for entry in log))
        sink = StringIO()
        self.assertEqual(serve(seed, source, sink, factory=Inquiry5), 0)
        self.assertEqual(list(map(json.loads, sink.getvalue().splitlines())),
                         [packet, *(entry["result"] for entry in log)])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plan = {"track": "inquiry-5", "models": ["public"], "seeds": [seed],
                    "packets": [packet["packet_id"]]}
            (directory / "plan.json").write_text(json.dumps(plan))
            (directory / "public-0.jsonl").write_text("\n".join(map(json.dumps, log)))
            report = replay(directory)
        self.assertEqual(report["counts"]["passed"], 1)
        self.assertEqual(report["runs"], len(log) - 1)
        self.assertEqual(report["models"]["public"]["draws"][0]["failed_checks"], [])
        self.assertEqual(
            report["models"]["public"]["passes_by_run_count"],
            {str(n): int(result["runs"] <= n) for n in (30, 60, 90, 120)},
        )


def _clock():
    """Commands advance a nine-position clock by 1, 2 or 3 places."""
    return {"bits": [0] * 5 + [1] * 4,
            "next": [[(i + step) % 9 for step in (1, 2, 3)] for i in range(9)]}


def _episode(*, complete=True):
    lab = Inquiry5("clock")
    lab._model = _clock()
    # Steps 1 and 2 each visit all positions. Step 3 has three separate cycles.
    last = [0, 0] + [2] * (3 if complete else 2)
    for word in [[0] * 9, [1] * 9, [2] * 3, [0] + [2] * 3, last]:
        lab.step({"run": word})
    return lab


def _submission(last=None):
    tests = [[0] * 48, [1] * 48, [2] * 48, [0] + [2] * 47, [0, 0] + [2] * 46,
             last or [0, 2] * 24]
    # Calculate displays by total displacement, independently of the transition table.
    forecast = [[int(x % 9 >= 5) for x in accumulate(a + 1 for a in word)] for word in tests]
    return {"model": _clock(), "tests": tests, "forecast": forecast}


class GradeTest(unittest.TestCase):
    def assertFailures(self, result, *names):
        self.assertEqual({key for key, ok in result["checks"].items() if not ok}, set(names))
        self.assertEqual(result["passed"], not names)

    def test_arbitrary_labels_except_reset(self):
        for order in ([0, 3, 4, 7, 5, 6, 2, 8, 1], [1, 0, 2, 3, 4, 5, 6, 7, 8]):
            with self.subTest(reset=order[0]):
                action = _submission()
                model = action["model"]
                action["model"] = {
                    "bits": [model["bits"][i] for i in order],
                    "next": [[order.index(t) for t in model["next"][i]] for i in order],
                }
                result = _episode().step(action)
                if order[0] == 0:
                    self.assertFailures(result)
                else:
                    self.assertFailures(result, "mechanism")

    def test_model_errors_despite_correct_forecasts(self):
        for change in ("edge", "display"):
            with self.subTest(change=change):
                action = _submission()
                if change == "edge":
                    action["model"]["next"][6][2] = 1
                else:
                    action["model"]["bits"][0] = 1
                self.assertFailures(_episode().step(action), "mechanism")

    def test_only_active_traversals_count_including_erased_readings(self):
        result = _episode(complete=False).step(_submission())
        self.assertEqual(result["visited_edges"], 26)
        self.assertFailures(result, "evidence")
        result = _episode().step(_submission())
        self.assertEqual(result["visited_edges"], 27)
        self.assertFailures(result)

    def test_all_edges_visited_but_one_alternative_undetected(self):
        # The first five tests visit all edges. This last test leaves the
        # 6 --2--> 1 redirection indistinguishable from 6 --2--> 0.
        action = _submission(([0] * 4 + [2]) * 9 + [0] * 3)
        result = _episode().step(action)
        self.assertEqual(result["undetected_alternatives"], 1)
        self.assertFailures(result, "falsification")
        # Even a model indistinguishable on those six tests is still wrong.
        action["model"]["next"][6][2] = 1
        self.assertFailures(_episode().step(action), "mechanism", "falsification")

    def test_distinct_tests_and_exact_forecasts_are_separate_requirements(self):
        action = _submission()
        for key in ("tests", "forecast"):
            action[key][4] = action[key][0][:]
        self.assertFailures(_episode().step(action), "design")
        action = _submission()
        action["forecast"][-1][-1] ^= 1
        self.assertFailures(_episode().step(action), "forecast")

    def test_malformed_submissions_fail_and_close_episode(self):
        invalid = (False, 1.0, -1, 10**500)
        cases = [
            (("model",), [None, {**_clock(), "extra": 0}]),
            (("model", "bits"), [[0] * 8]),
            (("model", "bits", 0), [*invalid, 2]),
            (("model", "next"), [_clock()["next"][:-1]]),
            (("model", "next", 0), [[1, 2]]),
            (("model", "next", 0, 0), [*invalid, 9]),
            (("tests",), [[[0] * 48] * 5]),
            (("tests", 0), [[0] * 47, [0] * 49]),
            (("tests", 0, 0), [*invalid, 3]),
            (("forecast",), [[[0] * 48] * 7]),
            (("forecast", 0), [[0] * 47, [0] * 49]),
            (("forecast", 0, 0), [*invalid, 2, None]),
        ]
        for path, values in cases:
            for value in values:
                with self.subTest(path=path, value=value):
                    lab = _episode()
                    action = _submission()
                    parent = action
                    for key in path[:-1]:
                        parent = parent[key]
                    parent[path[-1]] = value
                    result = lab.step(action)
                    self.assertFalse(result["passed"])
                    self.assertIn("error", result)
                    with self.assertRaisesRegex(ValueError, "closed"):
                        lab.step({"run": [0, 1]})
