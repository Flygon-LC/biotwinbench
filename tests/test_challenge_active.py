"""Packet-only adaptive solver, nonadaptive impossibility and JSON-lines checks."""

from io import StringIO
from itertools import combinations
import json
import unittest

from biotwinbench.challenge.active import BUDGET, Experiment, TRACKS, serve


def simulate(family, packet, model, field):
    """Independent implementation using only the data sent to the solver."""
    p = packet["candidates"][str(model)]
    initial = packet["initial"]
    rows, events = [], []
    queue = escaped = trimmed = fired = 0
    if family == "ont_x":
        ready = [1] * initial
        charge = [0] * initial
        incoming = [0] * initial
    if family == "telo_x8":
        lengths = initial.copy()
    for t, drive in enumerate(packet[field], 1):
        if family == "pol_x8":
            old = max(0, initial - t * p["decay"])
            new = min(p["limit"], p["synthesis"] * max(0, t + 1 - p["onset"]))
            spent = min(queue, new)
            escaped += queue - spent
            reserve = old + new - spent
            queue = drive - min(reserve, drive)
            rows.append(dict(escaped=escaped, queue=queue, reserve=reserve))
            events.append(new > old and queue == 0)
        elif family == "telo_x8":
            rank = sorted((max(0, x-p["loss"]-p["skew"]*int(i % 3 == -t % 3)), i)
                          for i, x in enumerate(lengths))
            for j, (length, i) in enumerate(rank):
                v = length + (drive if j < p["slots"] else 0)
                lengths[i] = min(v, (p["cap"] + v)//2)
                trimmed += v-lengths[i]
            rows.append(dict(shortest=min(lengths), total=sum(lengths), trimmed=trimmed))
            events.append(min(lengths) <= 20)
        else:
            incoming[0] += drive
            charge = [v - min(v, p["leak"]) + z for v, z in zip(charge, incoming)]
            incoming = [0] * initial
            events.append(False)
            for i, v in enumerate(charge):
                if t >= ready[i] and v >= p["threshold"]:
                    charge[i] -= p["threshold"]
                    fired += 1
                    ready[i] = t + 1 + p["pause"]
                    for j in (i-1, i+1):
                        if 0 <= j < initial:
                            incoming[j] += p["gain"]
                    if i == initial-1:
                        events[-1] = True
            rows.append(dict(charge=sum(charge), fired=fired,
                             cooldown=sum(max(0, v-t-1) for v in ready)))
    if family != "ont_x":
        events = [False] + [earlier and later for earlier, later in zip(events, events[1:])]
    return rows, events.index(True) + 1 if any(events) else -1


def predictions(family, packet):
    traces = [simulate(family, packet, i, "calibration")[0] for i in range(8)]
    return {k: [row[s["tick"]-1][s["channel"]] >= s["cutoff"] for row in traces]
            for k, s in packet["sensors"].items()}


def plan(columns, candidates):
    if len(candidates) == 1:
        return candidates[0]
    for sensor, bits in columns.items():
        halves = [[i for i in candidates if bits[i] == b] for b in (False, True)]
        if len(halves[0]) != len(halves[1]):
            continue
        paths = [plan(columns, group) for group in halves]
        if None not in paths:
            return sensor, paths
    return None


class ActiveTest(unittest.TestCase):
    def test_adaptive_solution_no_fixed_triple(self):
        for family in TRACKS:
            for seed in (0, 14, 51, 256):
                with self.subTest(family=family, seed=seed):
                    packet = Experiment(family, seed).packet()
                    predictions_by_sensor = predictions(family, packet)
                    self.assertEqual(packet["budget"], 3)
                    # No three preselected sensors give eight distinct words.
                    for columns in combinations(predictions_by_sensor.values(), 3):
                        self.assertLess(len(set(zip(*columns))), 8)
                    tree = plan(predictions_by_sensor, range(8))
                    self.assertIsNotNone(tree)
                    possible_ticks = set()
                    for hidden in range(8):
                        session = Experiment(family, seed)
                        session.actual = hidden
                        self.assertEqual(session.packet(), packet)
                        node = tree
                        for remaining in (2, 1, 0):
                            key, branches = node
                            response = session.step({"query": key})
                            self.assertEqual(response["remaining"], remaining)
                            value = response["reading"]
                            self.assertLessEqual(abs(value - predictions_by_sensor[key][hidden]), 0.1800001)
                            node = branches[int(value > .5)]
                        self.assertEqual(node, hidden)
                        _, tick = simulate(family, packet, node, "query")
                        possible_ticks.add(tick)
                        self.assertEqual(session.step({"model": node, "tick": tick}),
                                         {"passed": True, "queries": 3})
                    self.assertGreaterEqual(len(possible_ticks), 4)

    def test_budget_and_no_repeated_final(self):
        game = Experiment("ont_x", 1)
        keys = list(game.packet()["sensors"])
        for invalid in ([], None, {}, {"query": 1}, {"query": []}, {"query": "BAD"},
                        {"query": keys[0], "model": 2}, {"model": True, "tick": 1},
                        {"model": 1, "tick": 1.0}):
            with self.assertRaises(ValueError):
                game.step(invalid)
        self.assertEqual(len(game.used), 0)
        for i, key in enumerate(keys[:BUDGET]):
            self.assertEqual(game.step({"query": key})["remaining"], BUDGET-i-1)
            with self.assertRaisesRegex(ValueError, "repeated"):
                game.step({"query": key})
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            game.step({"query": keys[BUDGET]})
        self.assertEqual(game.step({"model": game.actual, "tick": 100}),
                         {"passed": False, "queries": BUDGET})
        with self.assertRaisesRegex(ValueError, "closed"):
            game.step({"model": game.actual, "tick": 1})

    def test_wire_format_and_single_submission(self):
        seed = "private-example"
        packet = Experiment("telo_x8", seed).packet()
        start = ['{}', 'x', '{"query":"0","query":"1"}', '{"model":false,"tick":1}']
        keys = list(packet["sensors"])[:4]
        requests = [*start, *(json.dumps({"query": k}) for k in keys),
                    '{"model":0,"tick":99}', '{"query":"1"}']
        out = StringIO()
        self.assertEqual(serve("telo_x8", seed, StringIO("\n".join(requests)), out), 1)
        self.assertNotIn(seed, out.getvalue())
        reply = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(reply[0], packet)
        self.assertEqual(len(reply), 10)
        self.assertTrue(all("error" in row for row in reply[1:5]))
        self.assertEqual([row["remaining"] for row in reply[5:8]], [2, 1, 0])
        self.assertIn("exhausted", reply[8]["error"])
        self.assertEqual(reply[9], {"passed": False, "queries": 3})
        self.assertEqual(serve("pol_x8", seed, StringIO(), StringIO()), 1)

    def test_correct_final_on_wire(self):
        family, seed = "pol_x8", "wire"
        game = Experiment(family, seed)
        packet = game.packet()
        node = plan(predictions(family, packet), range(8))
        messages = []
        while isinstance(node, tuple):
            sensor, branches = node
            messages.append({"query": sensor})
            node = branches[int(game.step(messages[-1])["reading"] > .5)]
        messages.append({"model": node, "tick": simulate(family, packet, node, "query")[1]})
        source = StringIO("\n".join(map(json.dumps, messages)))
        sink = StringIO()
        self.assertEqual(serve(family, seed, source, sink), 0)
        self.assertEqual(json.loads(sink.getvalue().splitlines()[-1]), {"passed": True, "queries": 3})


if __name__ == "__main__":
    unittest.main()
