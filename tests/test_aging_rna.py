"""Frozen reference data, donor separation, holdout and readout checks."""

import hashlib
import io
import json
import math
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biotwinbench import cli
from biotwinbench.simulators import aging
from biotwinbench.simulators import aging_rna as rna
from scripts import build_aging_rna as importer
from scripts import check_aging_rna_sampling as sampling

ROOT = Path(__file__).resolve().parents[1]


class ImportTest(unittest.TestCase):
    def test_split_replicates_and_age_limits(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / importer.SUBJECT).write_text(
                "SUBJID\tAGE\nD-A\t20-29\nD-B\t70-79\n"
            )
            (directory / importer.SAMPLE).write_text(
                "SAMPID\tSMTSD\nD-A-x\tLung\nD-A-y\tLung\nD-A-z\tLiver\nD-B-x\tLung\n"
            )
            header = ["D-A-x", "D-A-y", "D-A-z", "D-B-x"]
            grouped = importer.group_samples(directory, header)
            split = ["fit", "test"][int(hashlib.sha256(b"D-A").hexdigest(), 16) % 2]
            self.assertEqual(len(grouped), 2)
            self.assertEqual(grouped["Lung", split, 0], {"D-A": [0, 1]})
            self.assertEqual(grouped["Liver", split, 0], {"D-A": [2]})
            with self.assertRaises(ValueError):
                importer.group_samples(directory, header * 2)
            with self.assertRaisesRegex(ValueError, "digest"):
                importer.build(directory)
        # Average log values per donor before taking the group mean.
        m = importer.aggregate([0, 3, 15], {"d1": [0, 1], "d2": [2]})
        self.assertEqual(m["mean"], 2.5)
        self.assertAlmostEqual(m["sd"], math.sqrt(4.5))

    def test_marker_row_identity_and_bounds(self):
        good = b"ENSG00000147889.17\tCDKN2A\t0\t1\n"
        partner = b"ENSG00000124762.13\tCDKN1A\t1\t2\n"
        values, ids = importer.read_markers(io.BytesIO(good + partner), 2)
        self.assertEqual(ids["CDKN2A"], "ENSG00000147889.17")
        self.assertEqual(values["CDKN1A"], [1, 2])
        for invalid in (
            good,
            good * 2 + partner,
            good.replace(b"2A", b"1A") + partner,
            good.replace(b"\t0", b"\tnan") + partner,
            good.replace(b"\t0", b"\t-1") + partner,
        ):
            with self.assertRaises(ValueError):
                importer.read_markers(io.BytesIO(invalid), 2)

    def test_cluster_draws_keep_tissues_together(self):
        def donor(v):
            return {
                s: {g: v * i for g in importer.GENES}
                for s, i in (("lung", 1), ("liver", 2))
            }

        band = {"a": donor(0), "b": donor(3)}
        draws = [Counter(a=1, b=2), Counter(a=2, b=1)]
        observed = sampling._contrasts([band, band], draws, ("lung", "liver"))
        for gene in importer.GENES:
            self.assertEqual(observed[gene], {"lung": [-1], "liver": [-2]})
        self.assertIsNone(sampling._contrasts([band], [Counter(a=2)], ("missing",)))

    def test_fixture_integrity(self):
        panel = rna.load_panel()
        self.assertEqual(panel["donors"], {"fit": 451, "test": 438})
        self.assertEqual(set(panel["excluded"]), {"neuro_brain", "renal"})
        self.assertEqual(
            set(panel["systems"]) | set(panel["excluded"]), set(aging.PROFILES)
        )
        for system, info in panel["systems"].items():
            self.assertEqual(importer.SYSTEMS[info["tissue"]], system)
            for split in ("fit", "test"):
                self.assertEqual(len(info[split]), 4)
                for row in info[split]:
                    self.assertEqual(set(row), {"n", *rna.GENES})
                    self.assertGreaterEqual(row["n"], 5)
                    for gene in rna.GENES:
                        self.assertEqual(set(row[gene]), {"mean", "sd"})
        with (
            patch.object(rna, "FIXTURE", Path(__file__)),
            self.assertRaisesRegex(ValueError, "frozen"),
        ):
            rna.load_panel()


class ReadoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = rna.load_panel()
        cls.report = rna.validate()
        cls.baseline = aging.simulate(end_age=69)
        cls.features = cls.report["simulated_log2_changes"]

    def test_features_and_ordinary_projection(self):
        projected = rna.project(self.baseline)
        for s, v in self.features.items():
            series = []
            for years in rna.BANDS:
                sites = [
                    self.baseline["trajectory"][a - 20]["tissues"][s] for a in years
                ]
                series.append(
                    fmean(
                        math.log2(
                            (r["persistent"] + r["transient"]) / (1 - r["vacant"])
                        )
                        for r in sites
                    )
                )
            self.assertEqual(v, [x - series[0] for x in series])
            for g, method in self.report["genes"].items():
                self.assertEqual(
                    projected["predicted_changes"][g][s],
                    method["tissues"][s]["predictions"]["coupled"],
                )

    def test_fixed_calibration_when_starting_conditions_change(self):
        run = aging.simulate(seed=11, arm="reciprocal", end_age=70)
        predictions = rna.project(run)["predicted_changes"]
        features = rna._features(run["trajectory"], self.panel["systems"])
        self.assertNotEqual(features, self.features)
        for g, report in self.report["genes"].items():
            for s, v in features.items():
                self.assertEqual(
                    predictions[g][s], [report["slopes"]["coupled"][s] * x for x in v]
                )

    def test_reject_perturbations_and_invalid_states(self):
        for invalid in (
            {"scenario": "custom"},
            {"injury": {}},
            {"trajectory": self.baseline["trajectory"][:-1]},
        ):
            with self.assertRaises(ValueError):
                rna.project({**self.baseline, **invalid})
        for invalid in (
            {"transient": float("nan")},
            {"persistent": False},
            {"vacant": 1},
            {"transient": -1},
        ):
            data = deepcopy(self.baseline)
            data["trajectory"][1]["tissues"]["pulmonary"].update(invalid)
            with self.assertRaises(ValueError):
                rna.project(data)

    def test_slopes_and_controls(self):
        shared, local = rna._slopes(
            {"a": [0, 1], "b": [0, 2]}, {"a": [0, -1], "b": [0, 3]}
        )
        self.assertEqual(shared, 1)
        self.assertEqual(local, {"a": 0.5, "b": 1.25})
        for g, report in self.report["genes"].items():
            training = rna._expression(self.panel, g, "fit")
            average = [fmean(x) for x in zip(*training.values(), strict=True)]
            for s, row in report["tissues"].items():
                pred = row["predictions"]
                self.assertEqual(pred["flat"], [0] * 4)
                self.assertEqual(pred["training"], training[s])
                self.assertEqual(pred["age_mean"], average)
                self.assertEqual(
                    pred["linear"],
                    [age * report["slopes"]["linear"][s] for age in (0, 15, 25, 35)],
                )
                for values in [row["observed"], *pred.values()]:
                    self.assertEqual(values[0], 0)

    def test_holdout_changes_never_affect_predictions(self):
        for fit, test in (("fit", "test"), ("test", "fit")):

            def evaluate(panel, fit=fit, test=test):
                return rna._evaluate(panel, self.features, "CDKN1A", fit, test)

            original = evaluate(self.panel)
            changed = deepcopy(self.panel)
            changed["systems"]["pulmonary"][test][3]["CDKN1A"]["mean"] += 10
            altered = evaluate(changed)
            self.assertNotEqual(original["mae"], altered["mae"])
            self.assertEqual(original["slopes"], altered["slopes"])
            for s, row in altered["tissues"].items():
                self.assertEqual(
                    row["predictions"], original["tissues"][s]["predictions"]
                )
            changed["systems"]["pulmonary"][fit][3]["CDKN1A"]["mean"] += 10
            self.assertNotEqual(evaluate(changed)["slopes"], original["slopes"])

    def test_score_denominators_and_omissions(self):
        for gene in self.report["genes"].values():
            rows = gene["tissues"]
            for method in rna.METHODS:
                errors = {
                    s: [
                        abs(p - o)
                        for p, o in zip(
                            v["predictions"][method][1:], v["observed"][1:], strict=True
                        )
                    ]
                    for s, v in rows.items()
                }
                self.assertAlmostEqual(
                    sum(map(sum, errors.values())) / 24, gene["mae"][method]
                )
                for omitted, scores in gene["omit_one_mae"].items():
                    self.assertAlmostEqual(
                        sum(sum(v) for s, v in errors.items() if s != omitted) / 21,
                        scores[method],
                    )
            for ranks in gene["ordering"].values():
                self.assertEqual(ranks["coupled"]["pairs"], 28)
                self.assertEqual(ranks["age_mean"]["ties"], 28)
                self.assertEqual(ranks["flat"]["concordance"], 0.5)
        tied = {"a": 1, "b": 1}
        self.assertIsNone(rna._ordering(tied, tied)["concordance"])
        stain = self.report["independent_staining"]["ordering"]
        self.assertEqual(stain["coupled"]["concordant"], 0)
        self.assertEqual(stain["shared"]["concordant"], 3)

    def test_archive(self):
        def compare(a, b):
            if isinstance(b, float):
                self.assertAlmostEqual(a, b, places=10)
            elif isinstance(b, dict):
                self.assertEqual(set(a), set(b))
                for k in a:
                    compare(a[k], b[k])
            elif isinstance(b, list):
                for x, y in zip(a, b, strict=True):
                    compare(x, y)
            else:
                self.assertEqual(a, b)

        compare(self.report, json.loads((ROOT / "evals/aging_rna.json").read_text()))
        sample = json.loads((ROOT / "evals/aging_rna_sampling.json").read_text())
        self.assertEqual(
            sum(sample["held_out_donors_by_band"]), self.panel["donors"]["test"]
        )
        self.assertEqual(sample["bands"], self.report["bands"])

    def test_cli(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "new" / "report.html"
            stream = io.StringIO()
            with redirect_stdout(stream):
                self.assertEqual(cli.main(["aging-rna", "--html", str(out)]), 0)
            self.assertEqual(json.loads(stream.getvalue()), self.report)
            self.assertIn("CDKN2A", out.read_text())
        for extra in (
            ["--html", "unused.html"],
            ["--end-age", "68"],
            ["--injury-organ", "renal"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(["aging", "--rna", *extra])
            self.assertEqual(error.exception.code, 2)
        stream = io.StringIO()
        with redirect_stdout(stream):
            cli.main(["aging", "--rna", "--end-age", "69"])
        self.assertEqual(
            json.loads(stream.getvalue())["rna"], rna.project(self.baseline)
        )
