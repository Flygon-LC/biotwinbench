"""Check each proposed pathway, the two holdouts and the frozen comparison."""

import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biotwinbench import cli
from biotwinbench.simulators import aging
from biotwinbench.simulators import aging_feedback as feedback
from biotwinbench.simulators import tissue_aging as tissue

ROOT = Path(__file__).resolve().parents[1]


class LocalFeedbackTest(unittest.TestCase):
    def test_reject_invalid_feedback_before_rate_evaluation(self):
        p = tissue.PROFILES["renal"]
        args = (
            tissue.initial(p, 0.1, 0.03),
            p,
            tissue.Environment(*([0.5] * 8)),
            0.2,
            aging.Mechanisms(),
        )
        for bad in (1 / 0.6, -0.01, float("nan"), True):
            for name in ("workload", "replication"):
                with self.assertRaisesRegex(ValueError, "Feedback states"):
                    tissue.rates(*args, **{name: bad})

    def test_shared_clearance_and_memory(self):
        p = tissue.PROFILES["renal"]
        t = tissue.initial(p, 0.1, 0.03)
        env = tissue.Environment(*([0.5] * 8))
        for more in (0, 0.1):
            sample = t._replace(
                transient=t.transient + more, functional=t.functional - more
            )
            demand = 2.10 * sample.transient + 0.46 * sample.persistent
            for w in (0, 0.4, 1):
                d, f = tissue.rates(sample, p, env, 0.2, aging.Mechanisms(), workload=w)
                self.assertAlmostEqual(sum(d[:5]), 0.0)
                activity = 0.5 * p.immune_access * (1 - 0.6 * w) / (1 + 8 * demand)
                self.assertAlmostEqual(
                    f["clear_persistent"] / sample.persistent, 0.016 + 0.46 * activity
                )
                self.assertAlmostEqual(
                    f["clear_transient"] / sample.transient, 0.55 + 2.10 * activity
                )
                state = tissue.Feedback(w, 0)
                rates = tissue.feedback_rates(
                    sample, p, state, f["replacement"], "immune"
                )
                self.assertAlmostEqual(
                    rates.immune_workload, 4 * demand * (1 - w) - 0.35 * w
                )
                self.assertEqual(rates.replicative_stress, 0)

    def test_replication_cost_is_charged_on_actual_renewal(self):
        p = tissue.PROFILES["musculoskeletal"]
        t = tissue.injure(tissue.initial(p, 0.2, 0.1), 0.45)
        env = tissue.Environment(*([0.4] * 8))
        args = (t, p, env, 0.3, aging.Mechanisms(regeneration=0.6))
        base, original = tissue.rates(*args)
        r = 0.6
        d, f = tissue.rates(*args, replication=r)
        self.assertAlmostEqual(sum(d[:5]), 0)
        self.assertAlmostEqual(
            f["replacement"], original["replacement"] * (1 - 0.65 * r)
        )
        self.assertAlmostEqual(f["arrest"] - original["arrest"], t.stressed * 0.12 * r)
        self.assertAlmostEqual(
            d.dna_damage - base.dna_damage, 0.025 * r * (1 - t.dna_damage)
        )
        self.assertAlmostEqual(
            d.telomere_attrition - base.telomere_attrition,
            (1 - t.telomere_attrition)
            * (0.01 * r + 0.046 * (f["replacement"] - original["replacement"])),
        )
        self.assertAlmostEqual(
            d.stem_reserve - base.stem_reserve,
            -t.stem_reserve
            * (0.012 * r + 0.21 * (f["replacement"] - original["replacement"])),
        )
        rates = tissue.feedback_rates(
            t, p, tissue.Feedback(0, r), f["replacement"], "replication"
        )
        self.assertEqual(rates.immune_workload, 0)
        self.assertAlmostEqual(
            rates.replicative_stress,
            (0.012 * p.turnover + 0.8 * f["replacement"]) * (1 - r)
            - 0.06 * r * t.autophagy,
        )

    def test_switches_share_initial_conditions(self):
        start = aging.simulate(end_age=20)["trajectory"][0]
        for mode in aging.FEEDBACK_MODES:
            run = aging.simulate(end_age=21, feedback=mode)
            first, second = run["trajectory"]
            for name in aging.PROFILES:
                t = first["tissues"][name]
                for key in tissue.Tissue._fields:
                    self.assertEqual(t[key], start["tissues"][name][key])
                end = second["tissues"][name]
                if mode == "original":
                    self.assertNotIn("immune_workload", end)
                    continue
                self.assertEqual(t["immune_workload"], 0)
                self.assertEqual(t["replicative_stress"], 0)
                self.assertEqual(
                    end["immune_workload"] > 0, mode in ("immune", "combined")
                )
                self.assertEqual(
                    end["replicative_stress"] > 0, mode in ("replication", "combined")
                )
        with self.assertRaisesRegex(ValueError, "feedback"):
            aging.simulate(feedback="both")

    def test_injury_causality_and_refinement(self):
        opts = {"feedback": "combined", "end_age": 38, "arm": "reciprocal"}
        peer = aging.simulate(**opts)
        injury = {"injury_organ": "renal", "injury_age": 33, "injury_fraction": 0.7}
        hit = aging.simulate(**opts, **injury)
        fine = aging.simulate(**opts, **injury, steps_per_year=24)
        self.assertEqual(hit["trajectory"][:13], peer["trajectory"][:13])
        for key in tissue.Feedback._fields:
            self.assertEqual(
                hit["trajectory"][13]["tissues"]["renal"][key],
                peer["trajectory"][13]["tissues"]["renal"][key],
            )
            self.assertGreater(
                hit["trajectory"][14]["tissues"]["renal"][key],
                peer["trajectory"][14]["tissues"]["renal"][key],
            )
        self.assertLess(hit["peak_conservation_error"], 1e-12)
        for left, right in zip(hit["trajectory"], fine["trajectory"], strict=True):
            for name, t in left["tissues"].items():
                for key in (
                    *tissue.Feedback._fields,
                    "persistent",
                    "functional",
                    "reserve",
                ):
                    self.assertAlmostEqual(
                        t[key], right["tissues"][name][key], delta=1e-6
                    )
        self.assertNotEqual(
            hit["trajectory"][-1]["tissues"]["pulmonary"]["immune_workload"],
            peer["trajectory"][-1]["tissues"]["pulmonary"]["immune_workload"],
        )

    def test_implicit_scenario_keeps_selected_feedback(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "short.html"
            for opts, selected in (
                ([], "baseline"),
                (
                    [
                        "--injury-organ",
                        "renal",
                        "--injury-age",
                        "20",
                        "--change-age",
                        "20",
                    ],
                    "local_injury",
                ),
            ):
                with redirect_stdout(io.StringIO()):
                    cli.main(
                        [
                            "aging",
                            "--feedback",
                            "immune",
                            "--end-age",
                            "21",
                            *opts,
                            "--html",
                            str(out),
                        ]
                    )
                data = json.loads(
                    out.read_text().split('id="data">')[1].split("</script>")[0]
                )
                self.assertEqual(data["selected"], selected)
                self.assertEqual(data["runs"][selected]["feedback"], "immune")
                self.assertEqual(
                    data["initialReference"],
                    "baseline" if opts else "original_baseline",
                )

    def test_response_probe_counts_changed_measurements_separately(self):
        from scripts.check_aging_response import _probe, _summarize

        ref, changed = [
            _probe((50, "renal", mode)) for mode in ("reference", "clearance")
        ]
        self.assertNotEqual(ref[0], changed[0])
        result = _summarize([(ref, ref), (ref, changed)])
        self.assertEqual(result["identical_year_one_responses"], 1)
        self.assertEqual(result["measurements"], 18)
        self.assertEqual(
            result["changed_measurements"],
            sum(ref[0][key] != changed[0][key] for key in ref[0]),
        )
        self.assertEqual(
            result["median_absolute_recovery_change_pp"],
            abs(ref[1]["recovery_pct"] - changed[1]["recovery_pct"]) / 2,
        )

    def test_cli_and_view(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "body.html"
            with redirect_stdout(io.StringIO()):
                cli.main(
                    [
                        "aging",
                        "--feedback",
                        "combined",
                        "--scenario",
                        "baseline",
                        "--end-age",
                        "21",
                        "--html",
                        str(out),
                    ]
                )
            data = json.loads(
                out.read_text().split('id="data">')[1].split("</script>")[0]
            )
            run = data["runs"]["baseline"]
            self.assertEqual(run["feedback"], "combined")
            self.assertEqual(data["initialReference"], "original_baseline")
            self.assertEqual(
                {v["feedback"] for v in data["runs"].values()},
                set(aging.FEEDBACK_MODES),
            )
            self.assertEqual(
                data["runs"]["original_baseline"]["tissues"]["renal"][
                    "immune_workload"
                ],
                [0, 0],
            )
            self.assertGreater(run["tissues"]["renal"]["replicative_stress"][1], 0)


class HumanComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = feedback.validate()
        cls.telo = cls.results["telomeres"]

    def test_frozen_fixture_and_scores(self):
        with (
            patch.object(feedback, "FIXTURE", Path(__file__)),
            self.assertRaisesRegex(ValueError, "frozen"),
        ):
            feedback.load_panel()
        panel = feedback.load_panel()["cycles"]
        self.assertEqual(
            [sum(r["n"] for r in cycle) for cycle in panel.values()], [3310, 3930]
        )
        for group in panel.values():
            self.assertEqual([r["start_age"] for r in group], list(range(20, 80, 10)))

        def check(a, b):
            if isinstance(b, float):
                self.assertAlmostEqual(a, b, delta=1e-10)
            elif isinstance(b, list):
                for x, y in zip(a, b, strict=True):
                    check(x, y)
            elif isinstance(b, dict):
                self.assertEqual(a.keys(), b.keys())
                for k, v in b.items():
                    check(a[k], v)
            else:
                self.assertEqual(a, b)

        check(
            self.results, json.loads((ROOT / "evals/aging_feedback.json").read_text())
        )

    def test_outcome_isolation_in_both_directions(self):
        for label in ("primary", "reverse", "older", "older_reverse"):
            report = self.telo[label]
            fit, test = report["fit_cycle"], report["test_cycle"]
            original = feedback.load_panel()["cycles"]
            modified = deepcopy(original)
            older = label.startswith("older")
            for r in modified[test]:
                r["mean"] += 10
            if older:
                self.assertEqual(report["bands"], ["50–59", "60–69", "70–79"])
                self.assertNotIn("training", report["mae"])
                for r in modified[fit][3:]:
                    r["mean"] += 10
            rerun = feedback._compare(
                modified, self.telo["features"], fit, test, older=older
            )
            self.assertEqual(report["fits"], rerun["fits"])
            self.assertEqual(report["predictions"], rerun["predictions"])
            self.assertNotEqual(report["mae"], rerun["mae"])
            for key, pred in report["predictions"].items():
                errors = [p - y for p, y in zip(pred, report["observed"], strict=True)]
                self.assertAlmostEqual(report["mae"][key], fmean(map(abs, errors)))
                self.assertAlmostEqual(
                    report["diagnostics"][key]["rmse"],
                    fmean(e**2 for e in errors) ** 0.5,
                )

    def test_linear_and_model_fits(self):
        self.assertEqual(
            self.telo["features"]["age"], [24.5, 34.5, 44.5, 54.5, 64.5, 74.5]
        )
        primary = self.telo["primary"]
        target = self.telo["reverse"]["observed"]
        self.assertEqual(primary["predictions"]["training"], target)
        for name, x in self.telo["features"].items():
            pred = primary["predictions"][name]
            self.assertAlmostEqual(fmean(pred), fmean(target))
            self.assertAlmostEqual(
                sum(a * (b - c) for a, b, c in zip(x, pred, target, strict=True)), 0
            )
            # All six errors have the same sign, so MAE alone cannot distinguish these fits.
            self.assertAlmostEqual(
                primary["mae"][name], fmean(primary["observed"]) - fmean(target)
            )

    def test_tissue_readout_consistency(self):
        with redirect_stdout(io.StringIO()) as buf:
            cli.main(["aging", "--feedback", "combined", "--rna", "--end-age", "69"])
        projection = json.loads(buf.getvalue())["rna"]["predicted_changes"]
        ref = json.loads((ROOT / "evals/aging_rna.json").read_text())
        for gene, summary in self.results["rna"].items():
            held = ref["genes"][gene]
            self.assertAlmostEqual(summary["mae"]["original"], held["mae"]["coupled"])
            for system, points in projection[gene].items():
                y = held["tissues"][system]["observed"]
                err = sum(abs(a - b) for a, b in zip(y, points, strict=True)) / 3
                self.assertAlmostEqual(
                    summary["mae_by_tissue"][system]["combined"], err
                )
        self.assertEqual(len(self.results["organs"]), 7)

    def test_supplementary_pairings_and_sensitivity(self):
        from scripts.check_aging_feedback import _pair

        pairs = json.loads((ROOT / "evals/aging_feedback_pairs.json").read_text())
        for report in pairs["modes"].values():
            self.assertLess(report["peak_site_error"], 1e-10)
            for rows in report["injuries"].values():
                self.assertEqual(set(rows["systems"]), set(aging.PROFILES))
                for k, v in rows["mean"].items():
                    self.assertAlmostEqual(
                        v, fmean(t[k] for t in rows["systems"].values())
                    )
        sensitivity = pairs["developmental_sensitivity"]
        self.assertEqual(sensitivity["organ"], "renal")
        self.assertEqual(sensitivity["injury_age"], 80)
        draws = sensitivity["draws"]
        self.assertEqual(len(draws), 10)
        self.assertEqual(
            {(row["seed"], row["arm"]) for row in draws},
            {(i, a) for i in range(5) for a in ("original", "reciprocal")},
        )
        for draw in draws:
            results = draw["outcomes"]
            self.assertEqual(set(results), set(aging.FEEDBACK_MODES))
            for metric, order in (
                ("recovery_pct", ["combined", "replication", "immune", "original"]),
                (
                    "excess_persistent_pp",
                    ["original", "replication", "immune", "combined"],
                ),
            ):
                self.assertEqual(
                    sorted(results, key=lambda k: results[k][metric]), order
                )
        control = aging.simulate(feedback="combined", end_age=35)
        hit = aging.simulate(
            feedback="combined", injury_organ="renal", injury_age=30, end_age=35
        )
        observed = _pair(control, hit, "renal", 30)
        reference = pairs["modes"]["combined"]["injuries"]["30"]["systems"]["renal"]
        for k, v in reference.items():
            self.assertAlmostEqual(v, observed[k])
        hit["trajectory"][0]["age"] = -1
        with self.assertRaisesRegex(ValueError, "pre-event"):
            _pair(control, hit, "renal", 30)
        test = json.loads((ROOT / "evals/aging_telomere_sensitivity.json").read_text())
        self.assertEqual(sum(test["omissions"].values()), 57)
        for split in test["combined_minus"].values():
            for row in split.values():
                self.assertEqual(row["lower"] + row["higher"] + row["tied"], 57)
