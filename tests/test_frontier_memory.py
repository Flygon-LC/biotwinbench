"""Order-sensitive hidden memory checks."""

import json
import math
import unittest
from statistics import fmean
from unittest.mock import patch

from biotwinbench.discovery import frontier_memory as memory
from biotwinbench.discovery.hidden import _fit


def _rmse(values, predicted):
    return math.sqrt(
        fmean((a - b) ** 2 for a, b in zip(values, predicted, strict=True))
    )


def _controls(train, tests):
    xs, ys = zip(*train)
    weights = _fit([[1.0, *x] for x in xs], ys, penalty=1.0)
    ridge, neighbors = [], []
    for x in tests:
        ridge.append(weights[0] + sum(v * w for v, w in zip(x, weights[1:])))
        distances = sorted(
            (sum((a - b) ** 2 for a, b in zip(x, t)), z) for t, z in train
        )
        neighbors.append(fmean(z for _, z in distances[:7]))
    return [[fmean(ys)] * len(tests), ridge, neighbors]


class MemoryTests(unittest.TestCase):
    def test_packet_contract(self):
        public, targets = memory.make(87)
        self.assertEqual((public, targets), memory.make(87))
        self.assertNotEqual(public, memory.make(88)[0])
        self.assertEqual(set(public), {"description", "train", "test"})
        self.assertEqual(set(targets), {"shift", "reversal"})
        self.assertEqual(set(public["test"]), set(targets))
        self.assertTrue(200 <= len(public["train"]) <= 500)
        rows = public["train"].copy()
        for group, xs in public["test"].items():
            self.assertEqual(len(xs), 48)
            rows.extend(zip(xs, targets[group], strict=True))
        self.assertEqual(len({tuple(x) for x, _ in rows}), len(rows))
        for x, y in rows:
            self.assertEqual(len(x), 24)
            for v in (*x, y):
                self.assertEqual(type(v), float)
                self.assertTrue(math.isfinite(v))
                self.assertEqual(round(v, 7), v)

    def test_reversal_matches_and_order_signal(self):
        public, targets = memory.make(123)
        by_trace = {
            tuple(x): y for x, y in zip(public["test"]["reversal"], targets["reversal"])
        }
        mirrored = [by_trace[x[::-1]] for x in by_trace]
        self.assertGreater(_rmse(mirrored, targets["reversal"]), 0.15)
        self.assertFalse(set(by_trace) & {tuple(x) for x, _ in public["train"]})

    def test_reference_only_uses_public_training(self):
        public, _ = memory.make(9)
        packet = json.loads(json.dumps(public))
        with (
            patch.object(
                memory, "make", side_effect=AssertionError("regenerated world")
            ),
            patch.object(
                memory, "Random", side_effect=AssertionError("accessed random seed")
            ),
        ):
            pred = memory.reference(packet)
            self.assertEqual(packet, public)
            transformed = {
                "train": [[x, -y] for x, y in packet["train"]],
                "test": {"unseen": packet["test"]["shift"][::-1]},
            }
            self.assertEqual(
                memory.reference(transformed)["unseen"],
                [-v for v in pred["shift"][::-1]],
            )

    def test_beats_controls_out_of_sample(self):
        for seed in range(12):
            p, g = memory.make(seed)
            pred = memory.reference(p)
            for key, xs in p["test"].items():
                with self.subTest(seed=seed, domain=key):
                    best = min(_rmse(g[key], b) for b in _controls(p["train"], xs))
                    self.assertLess(_rmse(g[key], pred[key]), 0.7 * best)
