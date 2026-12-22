"""Offline checks of the within-participant lung function analysis."""

import hashlib
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import build_lung_change as lung

ROOT = Path(__file__).resolve().parents[1]


def visit(person, when, fvc, dlco, marker=1):
    meta = {
        "comet_id": person,
        "follow-up time": when,
        "age": "60",
        "gender": "F",
        "smoker": "0",
        "fvc_pp": str(fvc),
        "dlco_pp": str(dlco),
        "fvc_raw": "3.0",
        "fvc_decline_10": "1",
    }
    return "sample", meta, (marker,) * 6


class LungChangeTest(unittest.TestCase):
    def test_exact_matching_visit_specific_missingness_and_predictors(self):
        records = [
            visit("A", "12mo", 66, 29, 900),
            visit("B", "8mo", 72, 51),
            visit("A", "Baseline", 70, 28),
            visit("B", "Baseline", 72, 54, 2),
            visit("B", "12mo", 75, math.nan),
            visit("C", "12mo", 60, 50),
            visit("D", "Baseline", 75, 43, math.nan),
            visit("D", "12mo", 70, 33),
        ]
        pairs, counts = lung.pair_visits(records)
        self.assertEqual(counts["distinct_ids"], 4)
        self.assertEqual(counts["complete_baselines"], 2)
        self.assertEqual(counts["eligible_all_horizons"], 0)
        self.assertEqual(pairs["4mo"], [])
        self.assertEqual(pairs["8mo"], [((60, 1, 0, 72, 54) + (2,) * 6, (0, -3))])
        self.assertEqual(pairs["12mo"], [((60, 1, 0, 70, 28) + (1,) * 6, (-4, 1))])
        # No follow-up features or repeated decline flags can enter a prediction.
        records[0][1].update(age="90", smoker="1", gender="M")
        records[2][1].update(fvc_decline_10="0", fvc_raw="7.0")
        self.assertEqual(lung.pair_visits(records), (pairs, counts))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            lung.pair_visits(records + [records[0]])

    def test_training_only_scaling_and_leave_one_out(self):
        # Training means 3 and 7, population SDs 2 and 0. Only column 1 fits.
        x = [(1, 7), (5, 7), (9, 25)]
        y = [1.9, 4.1, 120]
        expected = 3 + (9 - 3) / 2
        self.assertAlmostEqual(lung.leave_one_out(x, y)[2], expected)
        y[2] = -1000
        self.assertAlmostEqual(lung.leave_one_out(x, y)[2], expected)
        self.assertAlmostEqual(lung.forecast([(8,), (8,)], [4, 8], (7,)), 6)
        with self.assertRaisesRegex(ValueError, "two complete"):
            lung.leave_one_out(x[:1], y[:1])

    def test_paired_resampling_and_unchanged_control(self):
        with (
            patch.object(lung, "leave_one_out", side_effect=[[0, 2], [1, 1]]),
            patch.object(lung, "DRAWS", 100),
        ):
            row = lung.score([(), ()], [2, 0])
        self.assertEqual(row["nonzero_changes"], 1)
        self.assertEqual(row["mean_change"], 1)
        self.assertEqual(row["paired_95_percentiles"], [-1, -1])
        self.assertEqual(row["metrics"]["unchanged"]["mae"], 1)
        self.assertEqual(row["metrics"]["panel"]["r2"], 0)
        self.assertFalse(row["panel_improves"])

    def test_source_pins_and_exact_symbols(self):
        table = b"ID\tGene Symbol\na\tCDKN2A\nb\tCDKN2A /// X\n"
        with TemporaryDirectory() as root:
            directory = Path(root)
            (directory / lung.MATRIX).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                lung.build(directory)
            path = directory / "platform"
            path.write_bytes(
                b"!platform_table_begin\n"
                + table.replace(b"\n", b"\r\n")
                + b"!platform_table_end\n"
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                lung.annotation(path)
            with patch.object(lung, "TABLE_SHA256", hashlib.sha256(table).hexdigest()):
                self.assertEqual(lung.annotation(path), {"a": "CDKN2A"})

    def test_aggregate_archive(self):
        archive = json.loads((ROOT / "evals/lung_change.json").read_text())
        self.assertFalse(archive["passed_both_12mo"])
        self.assertEqual(archive["counts"]["complete_baselines"], 73)
        self.assertEqual(archive["counts"]["eligible_all_horizons"], 48)
        self.assertEqual(set(archive["probes"]), set(lung.GENES))
        self.assertEqual(sum(map(len, archive["probes"].values())), 19)
        for visit, n in zip(lung.HORIZONS, (69, 62, 59), strict=True):
            rows = archive["horizons"][visit]
            self.assertEqual(rows["n"], n)
            for name in lung.OUTCOMES:
                row = rows[name]
                metrics = row["metrics"]
                self.assertGreater(row["panel_minus_clinical_rmse"], 0)
                self.assertAlmostEqual(
                    metrics["panel"]["rmse"] - metrics["clinical"]["rmse"],
                    row["panel_minus_clinical_rmse"],
                    delta=0.000002,
                )
                sd = math.sqrt(
                    metrics["unchanged"]["rmse"] ** 2 - row["mean_change"] ** 2
                )
                for m in metrics.values():
                    self.assertAlmostEqual(m["rmse"] / math.sqrt(1 - m["r2"]), sd, 5)
        self.assertEqual(rows["fvc_pp"]["nonzero_changes"], 57)
        self.assertEqual(rows["dlco_pp"]["nonzero_changes"], 58)
        self.assertAlmostEqual(rows["fvc_pp"]["panel_minus_clinical_rmse"], 0.596773)
        self.assertAlmostEqual(rows["dlco_pp"]["panel_minus_clinical_rmse"], 0.121461)
