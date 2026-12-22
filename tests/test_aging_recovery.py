"""The retired packet, its answer key, controls and every saved score must agree."""

import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import fmean

from biotwinbench.challenge import aging_leaderboard as board
from biotwinbench.challenge import aging_recovery as recovery
from biotwinbench.challenge.rounds import load_object

ARCHIVE = Path(__file__).resolve().parents[1] / "evals/aging_recovery"


class RecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_object(ARCHIVE / "plan.json")
        cls.packet = load_object(ARCHIVE / "packet.json")
        cls.truth = load_object(ARCHIVE / "key.json")

    def test_paired_design_and_masking(self):
        train, test = self.packet["train"], self.packet["test"]
        self.assertEqual(len(train), 60)
        self.assertEqual(len(test), 24)
        self.assertFalse(any("answer" in row for row in test))
        self.assertEqual({r["id"] for r in test}, set(self.truth))
        self.assertEqual(
            Counter(x["mechanism"] for x in self.truth.values()),
            dict.fromkeys(recovery.CLASSES, 4),
        )
        systems = set(recovery.aging.PROFILES)
        self.assertEqual(
            {(r["organ"], r["answer"]["mechanism"]) for r in train},
            {(s, m) for s in systems for m in recovery.CLASSES},
        )
        counts = Counter(row["organ"] for row in test)
        self.assertEqual(set(counts), systems)
        self.assertEqual(sorted(counts.values()), [2] * 6 + [3] * 4)
        design = list(recovery._design(self.plan["seed"]))
        self.assertEqual(len({d[-1]["seed"] for d in design}), 84)
        sample = next(d for d in design if d[0] == "test")
        _, observed, answer = recovery._case(sample)
        self.assertEqual(observed, test[0])
        self.assertEqual(answer, self.truth[observed["id"]])
        # A change in a birthday flux must never disclose a hidden setting in
        # the nine state measurements taken before the injury.
        settings = sample[-1]
        baseline = recovery.aging.simulate(
            seed=settings["seed"],
            arm=settings["arm"],
            steps_per_year=settings["steps_per_year"],
            end_age=observed["age"],
        )["trajectory"][-1]["tissues"][observed["organ"]]
        self.assertEqual(
            observed["before"], {k: round(baseline[k], 5) for k in recovery.MEASURES}
        )

    def grade(self, answers, **overrides):
        entry = {"packet_id": self.packet["packet_id"], "answers": answers}
        return recovery.grade(self.packet, self.truth, {**entry, **overrides})

    def test_independent_score_components(self):
        self.assertEqual(self.grade(self.truth)["score"], 100)
        key, label = next(iter(self.truth.items()))
        wrong = next(name for name in recovery.CLASSES if name != label["mechanism"])
        for change, expected in (
            ({"mechanism": wrong}, 60),
            ({"recovery_pct": label["recovery_pct"] - 5}, 85),
            ({"excess_persistent_pp": label["excess_persistent_pp"] + 0.1}, 85),
        ):
            result = self.grade({**self.truth, key: {**label, **change}})
            self.assertAlmostEqual(result["cases"][key]["score"], expected)
            self.assertAlmostEqual(result["score"], 100 - (100 - expected) / 24)

    def test_malformed_responses(self):
        key, label = next(iter(self.truth.items()))
        for change in (
            {"extra": 1},
            {"mechanism": "unknown"},
            {"mechanism": []},
            {"recovery_pct": False},
            {"recovery_pct": float("nan")},
            {"recovery_pct": 201},
            {"excess_persistent_pp": float("inf")},
            {"excess_persistent_pp": -101},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.grade({**self.truth, key: {**label, **change}})
        for answers in ({}, {**self.truth, key: {}}, {**self.truth, "extra": label}):
            with self.assertRaises(ValueError):
                self.grade(answers)
        for extra in ({"packet_id": "wrong"}, {"extra": None}):
            with self.assertRaises(ValueError):
                self.grade(self.truth, **extra)

    def test_archive_and_stability(self):
        result = board.replay(ARCHIVE)
        self.assertEqual(result, load_object(ARCHIVE / "results.json"))
        self.assertIn(self.plan["isolation"], board.markdown(result))
        self.assertEqual(
            set(result["protocol_notes"]), {"GPT-6.3 Astra", "Claude Opus 5.6"}
        )
        self.assertEqual(
            board.markdown(result), (ARCHIVE / "LEADERBOARD.md").read_text()
        )
        self.assertEqual(
            [r["model"] for r in result["controls"]], self.plan["controls"]
        )
        self.assertEqual(result["controls"][0]["correct"], 4)
        self.assertEqual(len(result["leave_one_organ_out"]), 10)
        for organ, trial in result["leave_one_organ_out"].items():
            scores = {
                row["model"]: fmean(
                    case["score"]
                    for case in row["cases"].values()
                    if case["organ"] != organ
                )
                for row in result["models"]
            }
            self.assertEqual(scores, trial["scores"])
            self.assertEqual(
                set(trial["leaders"]),
                {k for k in scores if scores[k] == max(scores.values())},
            )

    def test_extrapolation_uses_injury_age(self):
        report = board.replay(ARCHIVE)
        ages = report["by_age"]
        self.assertEqual(ages["max_train_age"], 74)
        self.assertEqual(ages["through_max"]["n"], 17)
        self.assertEqual(ages["above_max"]["n"], 7)
        for row in report["models"] + report["controls"]:
            for target in ("recovery", "persistent"):
                key = target + "_mae_pp"
                weighted = sum(
                    ages[g]["n"] * ages[g]["errors"][row["model"]][key]
                    for g in ("through_max", "above_max")
                )
                self.assertAlmostEqual(weighted / 24, row[key])

    def test_replay_rejects_changed_or_unaccounted_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "archive"
            shutil.copytree(ARCHIVE, dest)
            entry = next((dest / "submissions").glob("*.json"))
            for path, content, message in (
                (dest / "key.json", "{}", "answer key"),
                (dest / "packet.json", "{}", "Packet"),
                (entry, entry.read_text() + " ", "digest"),
                (entry, '{"answers": {}, "answers": {}}', "Duplicate"),
            ):
                original = path.read_bytes()
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, message):
                    board.replay(dest)
                path.write_bytes(original)
            new = entry.with_name("unknown.json")
            new.write_text(json.dumps({}))
            with self.assertRaisesRegex(ValueError, "inventory"):
                board.replay(dest)
            new.unlink()
            entry.unlink()
            with self.assertRaisesRegex(ValueError, "inventory"):
                board.replay(dest)
