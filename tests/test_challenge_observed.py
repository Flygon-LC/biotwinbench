"""Offline regression, split integrity, and observed packet tests."""

import json
import math
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from biotwinbench.challenge import data, observed
from biotwinbench.challenge.rounds import build_round, score_round
from scripts.prepare_observed import fetch


class ObservedTests(unittest.TestCase):
    def test_reference_statistics(self):
        # Independently checked using vectorized distances, least squares, and
        # direct donor-pair residuals before the GTEx data were reduced to moments.
        expected = [
            dict(rmse=.65593438689, bias=.05137941372, pool_rms=.14957053162,
                 macro_mae=.42627156622, late_minus_early=.90690451635),
            dict(fc_rmse=.22401601879, fc_skill=-.38910644834, hut_rmse=.14960082831,
                 hut_skill=-.23457389989, contrast_rmse=.24101160992),
            dict(pooled_rmse=.08308778750, skill=.02137997672, macro_rmse=.08324328669,
                 mean_slope=.13872111249, slope_sd=.06839431693),
        ]
        for case, reference in zip(observed.cases(1), expected, strict=True):
            self.assertEqual(reference.keys(), case.values.keys())
            for key, value in reference.items():
                self.assertAlmostEqual(case.values[key], value, places=9)

    def test_every_group_held_out_once(self):
        originals = [data.EMBRYOS, data.CHROMOSOMES, data.XCI_BLOCKS]
        for seed in (0, 2**127 + 18):
            for case, rows in zip(observed.cases(seed), originals, strict=True):
                folds = case.observations["folds"]
                groups = set(map(str, rows))
                self.assertEqual(len(groups), len(rows))
                held = []
                for train, test in observed._splits(folds):
                    fit, val = set(map(str, train)), set(map(str, test))
                    self.assertFalse(fit & val)
                    self.assertEqual(fit | val, groups)
                    held.extend(map(str, test))
                self.assertCountEqual(held, groups)

    def test_extract_invariants(self):
        self.assertEqual(len(data.GENES), 24)
        self.assertEqual(Counter(r[0] for r in data.EMBRYOS), {3: 9, 4: 13, 5: 22, 6: 18, 7: 17})
        for _, a, b in data.EMBRYOS:
            for pool in (a, b):
                self.assertEqual(len(pool), len(data.GENES))
                self.assertTrue(all(math.isfinite(v) and v >= 0 for v in pool))
        self.assertEqual([r[0] for r in data.CHROMOSOMES], list(range(1, 23)))
        self.assertEqual(sum(row[1] for row in data.CHROMOSOMES), 2900555906)
        self.assertEqual(data.CHROMOSOMES[8][2:], [125.53, 187.45, 2.0, 1.6, 1.90, 1.99])
        self.assertEqual(len(data.TISSUES), 8)
        self.assertEqual(len(data.XCI_BLOCKS), 8)
        self.assertEqual([r[0] for r in observed._moments(data.XCI_BLOCKS)],
                         [140, 137, 121, 158, 133, 112, 144, 134])
        for block in data.XCI_BLOCKS:
            for n, x, y, xx, xy, yy in block:
                self.assertGreaterEqual(n, 10)
                self.assertTrue(.5 <= x / (n * 1e6) <= 1 and .5 <= y / (n * 1e6) <= 1)
                self.assertLessEqual((n*xy - x*y)**2, (n*xx - x*x) * (n*yy - y*y))

    def test_detect_changed_extract_and_cache(self):
        self.assertEqual(sha256(Path(data.__file__).read_bytes()).hexdigest(),
                         "4db79227d4e9194703cac6fa45c3829d8e5f8da0d6dee8f9dc4c575a6dc2d045")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sdrf.txt").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "Bad cached file"):
                fetch(root)

    def test_recomputation_and_shortcuts(self):
        first = observed.cases(21)
        self.assertEqual(first, observed.cases(21))
        for seed in (3, 8, 75, 2**128 - 1):
            for old, case in zip(first, observed.cases(seed), strict=True):
                self.assertNotEqual(old.values, case.values)
                self.assertEqual(case.values.keys(), case.recovered.keys())
                self.assertEqual(case.values.keys(), case.shortcut.keys())
                for key, value in case.values.items():
                    self.assertAlmostEqual(value, case.recovered[key], places=10)
                self.assertTrue(any(abs(case.shortcut[k] - v) > case.tolerances[k] for k, v in case.values.items()))

    def test_packet_round_trip(self):
        seed = "observed-audit"
        family = ["observed"]
        suite, packet = build_round(seed, family)
        targets = {"ont_real1", "ont_real2", "ont_real3"}
        self.assertTrue(targets.issubset(t["id"] for t in packet["tasks"]))
        self.assertNotRegex(json.dumps(packet, allow_nan=False), r'GTEX-|SRR\d+|ERS\d+|E[3-7]\.\d+\.\d+|"gold"')
        answers = {}
        for task, public in zip(suite["tasks"], packet["tasks"], strict=True):
            if task["id"] not in targets:
                continue
            self.assertEqual(public["claim_scope"], "human-observational-cohort")
            self.assertEqual(task["sources"], public["observations"]["attribution"])
            answers[task["id"]] = dict(values=task["gold"]["values"], claim_scope=public["claim_scope"],
                                       rationale="Grouped retrospective estimates within these cohorts only.")
        submission = dict(packet_id=packet["packet_id"], answers=answers)
        self.assertEqual(score_round(seed, submission, family)["passed"], 3)


if __name__ == "__main__":
    unittest.main()
