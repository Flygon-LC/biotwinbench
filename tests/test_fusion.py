"""Public packet, held-out site, statistical score and diagnostics checks."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from biotwinbench.discovery import fusion


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet, cls.key = fusion.make(83)

    def test_site_isolation_and_hidden_targets(self):
        p = self.packet
        self.assertEqual(fusion.make(83)[0]["packet_id"], p["packet_id"])
        self.assertEqual((len(p["train"]), len(p["calibration"]), len(p["queries"])), (192, 64, 96))
        known = p["train"] + p["calibration"]
        self.assertEqual({r["site"] for r in known}, {"A", "B"})
        self.assertNotIn("device-C", {r["device"] for r in known})
        self.assertNotIn("outcomes", p)
        some_missing = some_bad = False
        for r in p["queries"].values():
            self.assertEqual((r["site"], r["device"]), ("C", "device-C"))
            self.assertNotIn("target", r)
            self.assertEqual([v["time"] for v in r["visits"]], [0, 1, 3, 4])
            for visit in r["visits"]:
                readings = visit["channels"]
                self.assertEqual(set(readings), set(fusion.CHANNELS))
                some_missing |= None in readings.values()
                some_bad |= "Exclude none" not in visit["note"]
                for name in fusion.IMAGES:
                    if readings[name] is not None:
                        self.assertEqual(len(readings[name]), 8)
                        self.assertTrue(all(len(line) == 8 and line.isdecimal() for line in readings[name]))
        self.assertTrue(some_missing and some_bad)

    def test_notes_masks_and_missing_channels(self):
        visits = [
            {
                "channels": {"protein": [v], "scan": None},
                "time": t,
                "note": f"Device zero +0.50. Exclude {bad}.",
            }
            for t, v, bad in [(0, 1.5, "none"), (1, 999, "protein"), (3, 7.5, "none")]
        ]
        fitted = fusion._features({"visits": visits}, ["protein", "scan"])
        self.assertEqual(fitted, [4.0, 2.0, 0.5, 0.0, 0.0, 0.0])

    def test_gaussian_proper_score_and_interval(self):
        key = {"packet_id": "x", "outcomes": {"a": 0, "b": 2}}
        f = {"mean": 0.0, "sd": 1.0}
        pred = {"packet_id": "x", "forecasts": {"a": f, "b": f}}
        stats = fusion.grade(key, pred)
        self.assertAlmostEqual(stats["rmse"], math.sqrt(2))
        self.assertAlmostEqual(stats["gaussian_nll"], 0.5 * math.log(2 * math.pi) + 1)
        self.assertAlmostEqual(stats["positive_brier"], 0.25)
        self.assertAlmostEqual(stats["coverage90"], 0.5)
        self.assertAlmostEqual(stats["mean_width90"], 3.2897072539)
        f["sd"] = 100
        self.assertGreater(fusion.grade(key, pred)["gaussian_nll"], stats["gaussian_nll"])

    def test_invalid_forecasts(self):
        submission = fusion.predict(self.packet)
        self.assertEqual(fusion.grade(self.key, submission)["n"], 96)
        for field, invalid in [("sd", 0), ("sd", -1), ("sd", True), ("mean", math.nan), ("mean", math.inf)]:
            bad = {**submission["forecasts"]["case000"], field: invalid}
            with self.assertRaises(ValueError):
                fusion.grade(
                    self.key, {**submission, "forecasts": {**submission["forecasts"], "case000": bad}}
                )
        with self.assertRaises(ValueError):
            fusion.grade(self.key, {**submission, "packet_id": "other"})
        submission["forecasts"].pop("case000")
        with self.assertRaises(ValueError):
            fusion.grade(self.key, submission)

    def test_archive_seed_and_public_comparison(self):
        saved = json.loads(Path("evals/discovery_v1/fusion.json").read_text())
        self.assertFalse(saved["scored_in_discovery"])
        self.assertEqual(saved["cases_per_method"], 288)
        self.assertEqual(len(saved["runs"]), 3)
        metrics = saved["runs"][0]["metrics"]
        self.assertTrue(set(fusion.CHANNELS) <= metrics.keys())
        self.assertIn("last_available", metrics)
        self.assertIn("ignore_notes", metrics)
        self.assertTrue(all(m["n"] == 96 for m in metrics.values()))

    def test_cli_rejects_changed_packet(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            path = Path(tmp) / "round"
            fusion.main(["new", str(path)])
            packet = json.loads((path / "packet.json").read_text())
            out = path / "submission.json"
            out.write_text(json.dumps(fusion.predict(packet)))
            fusion.main(["grade", str(path), str(out)])
            packet["train"][0]["target"] += 1
            (path / "packet.json").write_text(json.dumps(packet))
            with self.assertRaises(SystemExit):
                fusion.main(["grade", str(path), str(out)])
