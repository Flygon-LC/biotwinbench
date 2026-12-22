"""Independent checks for retrospective measurement transfer."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from biotwinbench.discovery import transfer


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "test"

    def create(self, seed=7):
        transfer.new(self.folder, seed)
        return transfer.read(self.folder / "public/packet.json")

    def test_disjoint_inputs_and_label_masking(self):
        pub = self.create()
        for name, p in pub["panels"].items():
            self.assertEqual((len(p["train"]), len(p["test"])), transfer.PANELS[name]["counts"])
            self.assertNotIn(p["target"], p["features"])
            source = {tuple(x) for x, y in p["train"]}
            self.assertFalse(source.intersection(map(tuple, p["test"].values())))
            for token, values in p["test"].items():
                self.assertRegex(token, r"^r\d{3}$")
                self.assertEqual(len(values), len(p["features"]))
        load = transfer._load

        def alter(name):
            train, test = load(name)
            return train, [(x, y + 100, group) for x, y, group in test]

        other = self.folder.parent / "altered"
        with patch.object(transfer, "_load", alter):
            transfer.new(other, 7)
        self.assertEqual(pub, transfer.read(other / "public/packet.json"))

    def test_baselines_and_paired_resampling(self):
        pub = self.create()
        result = transfer.grade(self.folder, transfer.baseline(pub), draws=200)
        self.assertEqual(result["panels"]["nhanes"]["blocks"], 42)
        self.assertEqual(result["panels"]["gtex"]["blocks"], 45)
        for row in result["panels"].values():
            self.assertEqual(row["skill_vs_ridge"], 0)
            self.assertEqual(row["paired_skill_ci95"], [0, 0])
            self.assertFalse(row["both_gain_intervals_positive"])
        median = transfer.grade(self.folder, transfer.baseline(pub, "median"), draws=200)
        for row in median["panels"].values():
            self.assertEqual(row["paired_median_gain_ci95"], [0, 0])
        key = transfer.read(self.folder / "private/key.json")
        exact = {n: {k: y[0] for k, y in panel.items()} for n, panel in key["labels"].items()}
        perfect = transfer.grade(self.folder, dict(packet_id=pub["packet_id"], predictions=exact), 200)
        for row in perfect["panels"].values():
            self.assertEqual(row["paired_skill_ci95"], [1, 1])
            self.assertTrue(row["both_gain_intervals_positive"])

    def test_reject_invalid_then_freeze_blind_entry(self):
        pub = self.create(None)
        sub = transfer.baseline(pub, "median")
        for value in (False, float("nan"), 1e50, "1", None):
            bad = copy.deepcopy(sub)
            bad["predictions"]["gtex"]["r000"] = value
            with self.assertRaises(ValueError):
                transfer.grade(self.folder, bad)
        bad = copy.deepcopy(sub)
        del bad["predictions"]["gtex"]["r001"]
        with self.assertRaises(ValueError):
            transfer.grade(self.folder, bad)
        report = transfer.grade(self.folder, sub, 100)
        self.assertEqual(transfer.grade(self.folder, sub, 100), report)
        sub["predictions"]["gtex"]["r000"] += 1
        with self.assertRaisesRegex(ValueError, "frozen"):
            transfer.grade(self.folder, sub)

    def test_provenance_and_packet_integrity(self):
        pub = self.create()
        with patch.object(transfer, "sha256") as checksum:
            checksum.return_value.hexdigest.return_value = "changed"
            with self.assertRaisesRegex(ValueError, "provenance"):
                transfer._load("nhanes")
        altered = copy.deepcopy(pub)
        altered["panels"]["gtex"]["test"]["r000"][0] = 100
        (self.folder / "public/packet.json").write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "packet"):
            transfer.grade(self.folder, transfer.baseline(pub, "median"))
