"""Conservation, split, counterfactual and replay tests for the standalone stressor."""
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from biotwinbench.discovery import highdim as hd


class HighDimTests(unittest.TestCase):
    def test_sparse_history_and_masked_test(self):
        packet, keys = hd.generate(815, 200)
        self.assertEqual((packet, keys), hd.generate(815, 200))
        self.assertNotEqual(packet["packet_id"], hd.generate(816, 200)[0]["packet_id"])
        self.assertEqual(len(packet["paired"]), 8)
        self.assertEqual(len(packet["observational"]), 12)
        self.assertEqual(packet["test"].keys(), keys.keys())
        for row in packet["test"].values():
            self.assertEqual(set(row), {"history"})
            for date, samples in row["history"]:
                self.assertLessEqual(date, hd.CUTOFF)
                self.assertEqual(len(samples), 50)
                self.assertEqual(len({idx for idx, _ in samples}), 50)
                self.assertTrue(all(0 <= idx < 200 for idx, _ in samples))

    def test_counterfactual_shares_noise(self):
        args = (200, list(range(10)), [0.] * 10)
        initial = hd._world(Random(214), *args, "paired")
        self.assertEqual(set(initial["difference"]), {0.})
        comparison = hd._world(Random(214), 200, list(range(10)), [.01] * 10, "paired")
        self.assertEqual(initial["history"], comparison["history"])
        self.assertEqual(initial["control"], comparison["control"])
        self.assertGreater(max(comparison["difference"]), 0)

    def test_lagged_graph_and_clipping(self):
        start = [[.5, .5] for _ in range(10)]
        drift = [[0., 0.] for _ in range(10)]
        lagged = [.62] * 10
        lagged[1] = .1
        result = hd._advance(start, lagged, [0.]*10, drift,
                             list(range(1, 10)) + [0], [2., -2.] + [0.]*8, False)
        self.assertLess(result[0][0], result[1][0])
        self.assertEqual(result[1], result[9])
        clipped = hd._advance(start, lagged, [0.]*10, drift,
                              list(range(10)), [2., -2.] + [0.]*8, True)
        self.assertEqual(clipped[:2], [[1., 1.], [0., 0.]])

    def test_oracle_and_invalid_forecasts(self):
        packet, key = hd.generate(313, 100)
        entry = dict(packet_id=packet["packet_id"], predictions=key)
        report = hd.score(packet, key, entry)
        for row in report["metrics"].values():
            self.assertEqual(row["candidate_mae"], 0.)
            self.assertEqual(row["skill_vs_paired_trend"], 1.)
        for v in (True, 1.1, float("nan"), None):
            bad = deepcopy(entry)
            bad["predictions"]["T00"]["control"][0] = v
            with self.assertRaises(ValueError):
                hd.score(packet, key, bad)
        for bad in (dict(entry, predictions={}), dict(entry, packet_id="bad")):
            with self.assertRaises(ValueError):
                hd.score(packet, key, bad)

    def test_blind_replay_and_lock(self):
        original = hd.generate
        with TemporaryDirectory() as tmp, patch.object(hd, "generate", lambda seed: original(seed, 100)):
            folder = Path(tmp) / "challenge"
            hd.new(folder)
            p = hd.read(folder / "public/packet.json")
            first = hd.baseline(p)
            self.assertEqual(hd.grade(folder, first), hd.grade(folder, first))
            with self.assertRaisesRegex(ValueError, "frozen"):
                hd.grade(folder, hd.baseline(p, persistence=True))
            report = hd.diagnostic(88)
            path = Path(tmp) / "diagnostic.json"
            hd.write(path, report)
            self.assertEqual(hd.replay(path), report)
            path.write_text('{"seed":88,"nodes":1}')
            with self.assertRaisesRegex(ValueError, "mismatch"):
                hd.replay(path)
