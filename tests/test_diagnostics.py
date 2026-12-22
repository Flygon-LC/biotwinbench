"""Rebuild retired records without archiving individual source measurements."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from biotwinbench.discovery import diagnostics, transfer
from biotwinbench.discovery.rounds import read, write


class DiagnosticPanelTest(unittest.TestCase):
    def test_roundtrip_incomplete_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "round"
            dest = Path(tmp) / "retired"
            schedule = diagnostics.prepare(root, ["alpha", "beta"])
            for k in diagnostics.SYSTEMS:
                public = read(root / "alpha" / f"{k}.json")
                write(
                    root / "alpha" / f"{k}-answer.json", dict(packet_id=public["packet_id"], expression=1)
                )
            write(
                root / "alpha/transfer-answer.json",
                transfer.baseline(read(root / "alpha/transfer.json"), "median"),
            )
            write(
                root / "beta/1-answer.json",
                dict(expression=["bad"], packet_id=schedule["tasks"]["1"]["packet_id"]),
            )
            results = diagnostics.retire(root, dest)
            self.assertEqual(diagnostics.replay(dest), results)
            alpha, beta = (results["results"][m] for m in ("alpha", "beta"))
            self.assertIsNotNone(alpha["median_worst_skill"])
            self.assertFalse(alpha["beats_both_controls_on_both_panels"])
            self.assertIsNone(beta["median_worst_skill"])
            self.assertEqual(beta["tasks"]["transfer"]["status"], "missing")
            self.assertEqual(beta["tasks"]["1"]["status"], "invalid")
            with gzip.open(dest / "retired.json.gz") as stream:
                archive = json.load(stream)
            self.assertNotIn("panels", archive["envelope"])
            self.assertEqual(set(archive["order"]), {"nhanes", "gtex"})
            results["results"]["alpha"]["median_worst_skill"] = 1.0
            (dest / "results.json").write_text(json.dumps(results))
            with self.assertRaisesRegex(ValueError, "changed"):
                diagnostics.replay(dest)

    def test_invalid_and_duplicate_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            for models in (["a", "a"], ["../evil", "second"], ["original", "other"]):
                with self.assertRaises(ValueError):
                    diagnostics.prepare(Path(tmp) / "round", models)
