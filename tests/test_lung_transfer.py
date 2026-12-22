"""Offline checks for the paired cross-series lung expression comparison."""

import io
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import build_lung_transfer as lung

ROOT = Path(__file__).resolve().parents[1]


class LungTransferTest(unittest.TestCase):
    def test_shifted_fields_and_multiple_probes(self):
        header = (
            "!Sample_geo_accession\tA\tB\n"
            "!Sample_title\tleft\tright\n"
            '!Sample_characteristics_ch1\t"Sex: F"\t"age: 50"\n'
            '!Sample_characteristics_ch1\t"age: 60"\t"Sex: M"\n'
            '"ID_REF"\t"A"\t"B"\n'
        )
        probes = {f"p{i}": g for i, g in enumerate(lung.GENES)}
        probes["extra"] = "CDKN1A"
        matrix = "".join(f'"p{i}"\t0\t2\n' for i in range(6)) + '"extra"\t4\t8\n'
        records, used = lung.read_matrix(io.StringIO(header + matrix), probes)
        a, b = records
        self.assertEqual(used, probes)
        self.assertEqual((a[1]["age"], b[1]["age"]), ("60", "50"))
        self.assertEqual((a[2][1], b[2][1]), (2, 5))
        with self.assertRaisesRegex(ValueError, "columns"):
            lung.read_matrix(
                io.StringIO(header.replace("A\tB", "B\tA") + matrix), probes
            )
        with self.assertRaisesRegex(ValueError, "Missing a marker"):
            lung.read_matrix(io.StringIO(header + matrix), {})

    def test_digest_guard_before_parsing(self):
        with TemporaryDirectory() as root:
            (Path(root) / next(iter(lung.SHA256))).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                lung.build(Path(root))

    def test_training_scale_and_unlabeled_marker_scaling(self):
        # Orthogonal, unit-variance features have a closed-form ridge solution.
        x = [
            (50 + 10 * a, (s + 1) / 2, m)
            for a in (-1, 1)
            for s in (-1, 1)
            for m in (-1, 1)
        ]
        y = [60 + 1.1 * ((age - 50) / 10 + 4 * f - 2 + 3 * m) for age, f, m in x]
        target = [(70, 0, 30), (90, 1, 40)]
        pred = lung.predict(x, y, target)
        for k, expected in (
            ("training_mean", [60, 60]),
            ("age_sex", [60, 66]),
            ("age_sex_panel", [57, 69]),
        ):
            for got, want in zip(pred[k], expected, strict=True):
                self.assertAlmostEqual(got, want)
        self.assertEqual(pred, lung.predict(x, y, [(70, 0, -5), (90, 1, 5)]))
        self.assertEqual(pred, lung.predict(x * 2, y * 2, target))

    def test_paired_resampling(self):
        pred = {"age_sex": [10, 10], "age_sex_panel": [9, 11]}
        with patch.object(lung, "DRAWS", 100):
            report = lung.score([8, 12], pred)
        self.assertEqual(report["paired_95_percentiles"], [-1, -1])
        self.assertEqual(report["metrics"]["age_sex_panel"], {"rmse": 1, "r2": 0.75})

    def test_aggregate_archive(self):
        archive = json.loads((ROOT / "evals/lung_transfer.json").read_text())
        self.assertFalse(archive["passed_both_directions"])
        self.assertEqual(archive["cohorts"]["GSE47460"]["n"], 92)
        self.assertEqual(archive["cohorts"]["GSE76925"]["n"], 151)
        for row in archive["cohorts"].values():
            self.assertEqual(row["n"], row["copd"] + row["controls"])
            self.assertEqual(set(row["probes"]), set(lung.GENES))
        fwd, rev = (
            archive["transfers"][name]
            for name in ("GSE47460_to_GSE76925", "GSE76925_to_GSE47460")
        )
        self.assertAlmostEqual(fwd["panel_minus_age_sex_rmse"], 2.222935)
        self.assertAlmostEqual(rev["panel_minus_age_sex_rmse"], -1.012597)
        for result, n in (
            (fwd, 151),
            (rev, 92),
            (rev["matched_pre_bd"], 69),
            (rev["matched_post_bd"], 69),
        ):
            self.assertEqual(result["n"], n)
            lo, hi = result["paired_95_percentiles"]
            self.assertLess(lo, 0)
            self.assertGreater(hi, 0)
            # Every model uses the same held-out target variance.
            estimates = [
                m["rmse"] / math.sqrt(1 - m["r2"]) for m in result["metrics"].values()
            ]
            self.assertLess(max(estimates) - min(estimates), 0.0001)
            self.assertLess(result["metrics"]["age_sex_panel"]["r2"], 0)
