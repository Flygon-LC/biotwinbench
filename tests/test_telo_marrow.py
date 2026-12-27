"""Offline checks of aggregate scores, conditional counts and provenance."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import mean, variance

from studies.telomere.marrow import replay, sources


class MarrowTests(unittest.TestCase):
    def setUp(self):
        self.saved = (replay.HERE / "results.json").read_text()
        self.counts = json.loads(self.saved)["aggregate_counts"]

    def test_paired_score_on_synthetic_binary_samples(self):
        train = {"n": [7, 8, 6, 5], "y6": [1, 5, 6, 2]}
        test = {"n": [6, 8, 4, 5], "y6": [4, 1, 3, 0]}
        r = replay.compare(train, test)
        self.assertEqual(r["pooled_probability"], 14.5 / 27)
        losses, null, variances = [], [], []
        for n, y, p in zip(
            test["n"], test["y6"], [1.5 / 8, 5.5 / 9, 6.5 / 7, 2.5 / 6], strict=True
        ):
            outcomes = [1] * y + [0] * (n - y)
            a = [(p - v) ** 2 for v in outcomes]
            b = [(14.5 / 27 - v) ** 2 for v in outcomes]
            losses.extend(a)
            null.extend(b)
            variances.append(n * variance(x - z for x, z in zip(a, b, strict=True)))
        self.assertAlmostEqual(r["quartile_brier"], mean(losses))
        self.assertAlmostEqual(r["pooled_brier"], mean(null))
        self.assertAlmostEqual(
            r["paired_se"], math.sqrt(sum(variances)) / sum(test["n"])
        )
        self.assertAlmostEqual(r["quartile_minus_pooled"], mean(losses) - mean(null))

    def test_no_target_calibration(self):
        train, test = self.counts["japan"], self.counts["nih"]
        a = replay.compare(train, test)
        b = replay.compare(train, dict(test, y6=[0] * 4))
        for key in ("quartile_probabilities", "pooled_probability"):
            self.assertEqual(a[key], b[key])
        self.assertEqual(a["pooled_probability"], 33.5 / 65)
        self.assertEqual(
            replay.compare(train, test, weight=0)["paired_normal_95"], [0, 0]
        )
        with self.assertRaises(ValueError):
            replay.compare(train, dict(test, y6=[1, 2, 3, 47]))

    def test_table_and_figure_consistency(self):
        narita = self.counts["narita"]
        t = replay.transitions(narita)
        self.assertAlmostEqual(t["table1"]["three_no"]["rate"], 13 / 66)
        self.assertEqual(t["table1"]["three_yes"]["rate"], 1)
        self.assertEqual(t["figure2"]["late_yes"], [2, 11])
        self.assertEqual(narita["checks"]["literal_rounded_six_month_totals"], [55, 66])
        narita["transposed_figure1"]["y6"][0][0] -= 1
        with self.assertRaises(ValueError):
            replay.transitions(narita)

    def test_external_cache_and_source_change(self):
        with self.assertRaises(ValueError):
            sources.verify(replay.HERE)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "7110.pdf").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed source"):
                sources.verify(folder)

    def test_replay_published_counts(self):
        r = replay.summarize(self.counts)
        self.assertEqual(replay.render(r), self.saved)
        self.assertGreater(r["japan_to_nih"]["paired_hoeffding_95"][0], 0)
        self.assertLess(r["sensitivity"]["halfway_to_pooled"]["paired_normal_95"][0], 0)
