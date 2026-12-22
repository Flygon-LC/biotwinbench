"""Exercise the serial recovery protocol on a small, invented simulation."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from biotwinbench import cli
from biotwinbench.challenge import aging_leaderboard as board
from biotwinbench.challenge import aging_recovery as recovery
from biotwinbench.challenge.aging_board_view import render
from biotwinbench.challenge.rounds import load_object


def trajectory(*, injury_organ, injury_fraction, **settings):
    """Six birthdays with easily checked injury gaps and autophagy readings."""
    rows = []
    for year in range(6):
        gap = 0.8 * injury_fraction * (1 - year / 10) if injury_organ else 0
        state = dict.fromkeys(recovery.MEASURES, 0.0)
        state.update(
            functional=0.8 - gap,
            stressed=0.2 + gap,
            autophagy=0.75 - (year**2 / 100 if injury_organ else 0),
        )
        rows.append({"tissues": dict.fromkeys(recovery.aging.PROFILES, state)})
    return {"trajectory": rows}


class SerialRecoveryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        (self.path / "submissions").mkdir()
        with patch.object(
            recovery.aging, "simulate", side_effect=trajectory
        ) as simulate:
            self.packet, self.truth = recovery.generate("unit-test", version=3)
        self.assertTrue(
            all(
                call.kwargs["feedback"] == "combined"
                and call.kwargs["steps_per_year"] == 6
                for call in simulate.call_args_list
            )
        )

    def archive(self):
        def write(name, data):
            path = self.path / name
            path.write_text(json.dumps(data), encoding="utf-8")
            return hashlib.sha256(path.read_bytes()).hexdigest()

        self.packet.pop("packet_id")
        packet_id = self.packet["packet_id"] = recovery.digest(self.packet)
        write("packet.json", self.packet)
        write("key.json", self.truth)
        commitment = {
            "version": 3,
            "date": "2026-12-22",
            "packet_id": packet_id,
            "key_sha256": recovery.digest(self.truth),
            "controls": ["Training median", "Nearest pattern"],
            "models": {"a": "Exact", "b": "Partial", "c": "Missing"},
            "requested_effort": "high",
            "instructions": "Synthetic unit test",
        }
        write("commitment.json", commitment)
        partial = self.truth.copy()
        for label, count, guess in (
            ("unchanged", 1, "impaired_repair"),
            ("impaired_autophagy", 3, "unchanged"),
        ):
            ids = [key for key, row in self.truth.items() if row["mechanism"] == label]
            for key in ids[:count]:
                partial[key] = dict(self.truth[key], mechanism=guess)
        submissions = {
            slug: write(
                f"submissions/{slug}.json", {"packet_id": packet_id, "answers": answers}
            )
            for slug, answers in (("b", partial), ("a", self.truth))
        }
        write(
            "plan.json",
            {
                **commitment,
                "seed": "unit-test",
                "isolation": "Invented archive.",
                "submissions": submissions,
                "protocol_notes": {"b": "Example disclosure."},
                "unscored": {"c": "No file."},
            },
        )

    def test_serial_observations_and_control(self):
        row = self.packet["test"][0]
        self.assertEqual(len(self.packet["train"]), 70)
        self.assertEqual(self.packet["rules"], recovery.SERIAL_RULES)
        self.assertEqual(row["autophagy"], [0.75, 0.74, 0.71])
        for year in (1, 2):
            gap = 0.8 * row["hit_fraction"] * (1 - year / 10)
            self.assertEqual(row[f"delta{year}"]["functional"], round(-gap, 5))
        self.assertEqual(self.truth[row["id"]]["recovery_pct"], 50)
        pattern = recovery._pattern(row)
        self.assertEqual(len(pattern), 24)
        for value, expected in zip(pattern[-3:], (0.75, -0.01, -0.03), strict=True):
            self.assertAlmostEqual(value, expected)

    def test_replay_scores_and_diagnostics(self):
        self.archive()
        with patch.object(recovery.aging, "simulate", side_effect=trajectory):
            result = board.replay(self.path, regenerate=True)
        self.assertEqual((result["version"], result["n"]), (3, 28))
        exact, partial = result["models"]
        self.assertEqual(exact["score"], 100)
        self.assertEqual(partial["correct"], 24)
        self.assertAlmostEqual(partial["score"], 100 - 40 * 4 / 28)
        groups = result["by_mechanism"]
        self.assertEqual(set(groups), set(recovery.SERIAL_CLASSES))
        self.assertEqual(groups["unchanged"]["correct"]["Partial"], 3)
        self.assertEqual(groups["impaired_autophagy"]["correct"]["Partial"], 1)
        self.assertTrue(all(group["n"] == 4 for group in groups.values()))
        for row in result["models"] + result["controls"]:
            self.assertEqual(
                sum(g["correct"][row["model"]] for g in groups.values()), row["correct"]
            )
        checks = result["leave_one_organ_out"]
        self.assertEqual(set(checks), set(recovery.aging.PROFILES))
        self.assertTrue(all(trial["leaders"] == ["Exact"] for trial in checks.values()))
        self.assertEqual(result["by_age"]["max_train_age"], 74)
        self.assertEqual(result["by_age"]["above_max"]["n"], 7)

    def test_reports_round_trip(self):
        self.archive()
        html = self.path / "board.html"
        args = ["aging-leaderboard", "--archive", str(self.path)]
        scores = self.path / "results.json"
        page = self.path / "LEADERBOARD.md"
        with redirect_stdout(io.StringIO()):
            cli.main([*args, "--json-out", str(scores), "--md-out", str(page)])
            cli.main([*args, "--check", "--html", str(html)])
        text, report = page.read_text(), html.read_text()
        for value in (
            "Round 3",
            "Unchanged",
            "Impaired autophagy",
            "Example disclosure.",
            "No file.",
        ):
            self.assertIn(value, text)
            self.assertIn(value, report)
        self.assertIn("| Partial | 3/4 | 1/4 |", text)
        self.assertIn("| renal | Exact |", text)
        self.assertIn("70 labeled examples", text)
        self.assertIn("seven choices", report)
        self.assertIn('data-label="Impaired autophagy">1 / 4', report)
        self.assertEqual(report, render(load_object(scores)))

    def test_rejects_tampering_even_when_packet_hashes_match(self):
        case = self.packet["test"][0]
        for change in (
            {"autophagy": [0.75, 0.74]},
            {"autophagy": [True, 0.74, 0.71]},
            {"delta2": {}},
            {"peer2": case["before"]},
        ):
            with self.subTest(change=change), patch.dict(case, change):
                self.archive()
                with self.assertRaisesRegex(ValueError, "observations"):
                    board.replay(self.path)
        key = next(k for k, v in self.truth.items() if v["mechanism"] == "unchanged")
        self.truth[key]["mechanism"] = "impaired_repair"
        self.archive()
        with self.assertRaisesRegex(ValueError, "mechanism inventory"):
            board.replay(self.path)
        plan = self.path / "plan.json"
        plan.write_text(json.dumps(dict(load_object(plan), requested_effort="other")))
        with self.assertRaisesRegex(ValueError, "commitment"):
            board.replay(self.path)


class SerialObservationTest(unittest.TestCase):
    def test_pair_collisions_include_extra_readings(self):
        from scripts.check_aging_response import _compare_serial

        row = {
            "before": {},
            "delta1": dict.fromkeys(recovery.MEASURES, 0),
            "delta2": dict.fromkeys(recovery.MEASURES, 0),
            "autophagy": [0.8, 0.79, 0.78],
        }
        values = {"recovery_pct": 90, "excess_persistent_pp": 0.1}
        reference = (row, values)
        changed = (dict(row, autophagy=[0.8, 0.79, 0.77]), values)
        later = (dict(row, delta2={**row["delta2"], "functional": 0.00001}), values)
        result = _compare_serial([(reference, x) for x in (reference, changed, later)])
        self.assertEqual(result["identical_year_one_responses"], 3)
        self.assertEqual(result["identical_both_deltas"], 2)
        self.assertEqual(result["identical_autophagy_series"], 2)
        self.assertEqual(result["identical_all_observations"], 1)


class RetiredSerialRoundTest(unittest.TestCase):
    def test_default_command_and_raw_mechanism_counts(self):
        folder = Path(__file__).resolve().parents[1] / "evals" / "aging_recovery_v3"
        plan = load_object(folder / "plan.json")
        key = load_object(folder / "key.json")
        report = board.replay(folder)
        self.assertEqual(report, load_object(folder / "results.json"))
        self.assertEqual(report["version"], 3)
        self.assertEqual(report["n"], 28)
        self.assertEqual(report["by_age"]["max_train_age"], 73)
        self.assertEqual(report["by_age"]["above_max"]["n"], 11)
        for name in plan["submissions"]:
            answers = load_object(folder / "submissions" / f"{name}.json")["answers"]
            for setting, group in report["by_mechanism"].items():
                ids = [
                    code
                    for code, target in key.items()
                    if target["mechanism"] == setting
                ]
                self.assertEqual(len(ids), 4)
                self.assertEqual(group["case_ids"], sorted(ids))
                self.assertEqual(
                    group["correct"][plan["models"][name]],
                    sum(answers[code]["mechanism"] == setting for code in ids),
                )
        with redirect_stdout(io.StringIO()) as stream:
            cli.main(["aging-leaderboard", "--check"])
        self.assertEqual(stream.getvalue(), (folder / "LEADERBOARD.md").read_text())
