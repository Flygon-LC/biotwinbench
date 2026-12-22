"""Synthetic input checks for the offline NHANES aggregate builder."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import build_aging_telomeres as builder


class TelomereImportTests(unittest.TestCase):
    def setUp(self):
        self.demo = [(i, 20 + 10 * i, 1) for i in range(6)]
        self.assays = [(i, 2) for i in reversed(range(6))]

    def test_weighting_age_endpoints_outliers_and_missing_data(self):
        extra = [
            (19, 1, 2),
            (29, 3, 10),
            (79, 1, 4),
            (80, 1, 2),
            (25, 0, 5),
            (30, float("inf"), 3),
            (55, 5, float("nan")),
            (65, 1, 0),
            (75, 2, -1),
        ]
        for key, (age, weight, ratio) in enumerate(extra, 6):
            self.demo.append((key, age, weight))
            self.assays.insert(0, (key, ratio))
        result = builder.aggregate(self.demo, self.assays)
        self.assertEqual([x["start_age"] for x in result], list(range(20, 80, 10)))
        self.assertEqual([x["n"] for x in result], [2, 1, 1, 1, 1, 2])
        self.assertEqual([x["mean"] for x in result], [8, 2, 2, 2, 2, 3])
        self.assertTrue(all(set(x) == {"start_age", "n", "mean"} for x in result))

    def test_bad_join_or_missing_band_fails(self):
        for demo, assays in [
            (self.demo * 2, self.assays),
            (self.demo, self.assays * 2),
            (self.demo, self.assays + [(10, 2)]),
            (self.demo, self.assays[1:]),
        ]:
            with self.assertRaises(ValueError):
                builder.aggregate(demo, assays)

    def test_digest_check_precedes_parsing(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "DEMO.xpt").write_bytes(b"not the CDC input")
            with self.assertRaisesRegex(ValueError, "digest"):
                builder.build(Path(directory))

    def test_omissions_preserve_other_strata_and_expand_peers(self):
        from scripts.check_aging_telomeres import _omissions, _summarize

        records = [
            (i, 20, 3, s, u)
            for i, (s, u) in enumerate([(1, 1), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3)])
        ]
        changes = list(_omissions(records))
        self.assertEqual(len(changes), 5)
        self.assertEqual([r[2] for r in changes[0]], [0, 0, 6, 3, 3, 3])
        self.assertEqual([r[2] for r in changes[-1]], [3, 3, 3, 4.5, 4.5, 0])
        self.assertEqual(_summarize([1e-16, -1, 0, 1])["tied"], 2)
        with self.assertRaisesRegex(ValueError, "two units"):
            list(_omissions(records[:2]))
