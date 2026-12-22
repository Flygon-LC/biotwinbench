"""Round 2 must be replayable without revealing the two year-one trajectories."""

import io
import json
import shutil
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from biotwinbench import cli
from biotwinbench.challenge import aging_leaderboard as board
from biotwinbench.challenge import aging_recovery as recovery
from biotwinbench.challenge.rounds import load_object

ARCHIVE = Path(__file__).resolve().parents[1] / "evals/aging_recovery_v2"


class MaskedRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_object(ARCHIVE / "plan.json")
        cls.packet = load_object(ARCHIVE / "packet.json")
        cls.truth = load_object(ARCHIVE / "key.json")

    def test_no_separate_peer_and_true_difference(self):
        cases = self.packet["train"] + self.packet["test"]
        self.assertEqual(self.packet["rules"], recovery.RESPONSE_RULES)
        self.assertEqual(
            Counter(v["mechanism"] for v in self.truth.values()),
            dict.fromkeys(recovery.CLASSES, 4),
        )
        self.assertEqual(
            Counter(r["organ"] for r in self.packet["train"]),
            dict.fromkeys(recovery.aging.PROFILES, 6),
        )
        for row in cases:
            self.assertFalse(
                {"hit1", "peer1", "immune_workload", "replicative_stress"} & row.keys()
            )
            for field in ("before", "delta1"):
                self.assertEqual(set(row[field]), set(recovery.MEASURES))
            self.assertLess(
                abs(sum(row["delta1"][k] for k in recovery.MEASURES[:5])), 2.6e-5
            )
        case = next(x for x in recovery._design(self.plan["seed"]) if x[0] == "test")
        _, key, _, organ, params = case
        observed = self.packet["test"][0]
        self.assertEqual(key, observed["id"])
        params["feedback"] = "combined"
        matched = [
            recovery.aging.simulate(**params, injury_organ=s)["trajectory"][-6:]
            for s in (None, organ)
        ]
        peer, hit = [[r["tissues"][organ] for r in rows] for rows in matched]
        for k in recovery.MEASURES:
            self.assertEqual(round(peer[0][k], 5), observed["before"][k])
            self.assertEqual(round(hit[1][k] - peer[1][k], 5), observed["delta1"][k])
        self.assertEqual(
            self.truth[key]["recovery_pct"],
            round(
                100
                * (
                    1
                    - (peer[5]["functional"] - hit[5]["functional"])
                    / (peer[0]["functional"] - hit[0]["functional"])
                ),
                7,
            ),
        )
        self.assertEqual(
            self.truth[key]["excess_persistent_pp"],
            round(100 * (hit[5]["persistent"] - peer[5]["persistent"]), 7),
        )

    def test_frozen_replay_and_standings(self):
        report = board.replay(ARCHIVE)
        self.assertEqual(report, load_object(ARCHIVE / "results.json"))
        self.assertEqual(report["version"], 2)
        self.assertEqual(
            board.markdown(report), (ARCHIVE / "LEADERBOARD.md").read_text()
        )
        self.assertEqual(
            set(self.plan["models"].values()),
            {m["model"] for m in report["models"]} | report["unscored"].keys(),
        )
        self.assertEqual(
            set(report["leave_one_organ_out"]), set(recovery.aging.PROFILES)
        )
        self.assertEqual(report["n"], 24)
        self.assertEqual(
            [v["model"] for v in report["controls"]],
            ["Training median", "Nearest pattern"],
        )
        self.assertEqual(report["controls"][0]["correct"], 4)
        for entry in report["models"] + report["controls"]:
            scores = []
            for case in entry["cases"].values():
                scores.append(
                    40 * case["correct"]
                    + 150 / (5 + case["recovery_error_pp"])
                    + 3 / (0.1 + case["persistent_error_pp"])
                )
            self.assertAlmostEqual(fmean(scores), entry["score"])
        self.assertEqual(
            report["models"],
            sorted(report["models"], key=lambda r: (-r["score"], r["model"])),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.html"
            with redirect_stdout(io.StringIO()):
                cli.main(
                    [
                        "aging-leaderboard",
                        "--archive",
                        str(ARCHIVE),
                        "--check",
                        "--html",
                        str(out),
                    ]
                )
            self.assertIn("Round 2", out.read_text())
            self.assertIn(report["models"][0]["model"], out.read_text())

    def test_documented_panel_and_public_disclosures(self):
        report = board.replay(ARCHIVE)
        by_age = report["by_age"]
        self.assertEqual(by_age["max_train_age"], 74)
        self.assertEqual(by_age["through_max"]["n"], 19)
        self.assertEqual(by_age["above_max"]["n"], 5)
        runs = self.plan["model_runs"]
        self.assertEqual(set(runs), set(self.plan["models"]))
        self.assertGreaterEqual(
            sum(run["elapsed_seconds"] > 300 for run in runs.values() if run), 3
        )
        # The public site limits each disclosure to 600 characters.
        for text in (
            report["isolation"],
            *report["protocol_notes"].values(),
            *report["unscored"].values(),
        ):
            self.assertLessEqual(len(text), 600)
        self.assertIn("23 seconds", report["protocol_notes"]["Claude Opus 5.6"])
        self.assertIn("administrator", report["protocol_notes"]["GPT-6.3 Astra"])

    def test_commitment_tampering_and_regeneration_version(self):
        with patch.object(
            board, "generate", return_value=(self.packet, self.truth)
        ) as generate:
            board.replay(ARCHIVE, regenerate=True, workers=2)
            generate.assert_called_once_with(self.plan["seed"], workers=2, version=2)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "pilot"
            shutil.copytree(ARCHIVE, dest)
            for key, value in (
                ("version", 3),
                ("packet_id", "changed"),
                ("requested_effort", "other"),
                ("models", {}),
            ):
                (dest / "plan.json").write_text(json.dumps({**self.plan, key: value}))
                with self.assertRaisesRegex(ValueError, "round|commitment"):
                    board.replay(dest)
        with self.assertRaisesRegex(ValueError, "round"):
            recovery.generate("sample", version=True)

    def test_nearest_neighbor_uses_public_injury_response(self):
        first = self.packet["train"][0]
        case = {k: v for k, v in first.items() if k != "answer"}
        self.assertEqual(len(recovery._pattern(case)), 12)
        self.assertEqual(
            recovery.controls({"train": self.packet["train"], "test": [case]})[
                "Nearest pattern"
            ][case["id"]],
            first["answer"],
        )
