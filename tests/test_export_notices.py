"""Source credits must travel with blind exports without changing scored inputs."""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from biotwinbench.blind_eval import export_blind_packets
from biotwinbench.challenge import bio_panel
from biotwinbench.challenge.biophysics import DATA_PATH
from biotwinbench.challenge.rounds import encode, export_round
from biotwinbench.cli import main
from biotwinbench.loader import load_json, load_suite

PILOT = Path(__file__).resolve().parents[1] / "evals" / "biophysics_v3_pilot"


class TestExportNotices(unittest.TestCase):
    def test_biophysics_cli_and_panel_keep_retired_ids(self):
        plan = load_json(PILOT / "plan.json")
        credit = DATA_PATH.with_name("ATTRIBUTION.txt").read_bytes()
        self.assertIn(b"MIT License", credit)
        self.assertIn(b"creativecommons.org/licenses/by/4.0/", credit)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            direct, public = root / "direct", root / "public"
            self.assertEqual(main(["export-blind", "--seed", plan["seeds"][0],
                                   "--suites", "biophysics", "-o", str(direct)]), 0)
            with patch.object(bio_panel.secrets, "token_hex", side_effect=plan["seeds"]):
                ids = bio_panel.prepare(root / "op", plan["models"], public_dir=public)
            self.assertEqual(ids, plan["packets"])
            self.assertEqual((direct / "blind_tasks.json").read_bytes(),
                             (public / "0" / "blind_tasks.json").read_bytes())
            for dest in [direct, *(public / str(i) for i in range(len(ids)))]:
                self.assertEqual({p.name for p in dest.iterdir()}, {"ATTRIBUTION.txt", "blind_tasks.json"})
                self.assertEqual((dest / "ATTRIBUTION.txt").read_bytes(), credit)
                packet = load_json(dest / "blind_tasks.json")
                packet_id = packet.pop("packet_id")
                self.assertEqual(packet_id, hashlib.sha256(encode(packet)).hexdigest())

    def test_fixed_ontogeny_exports_only_public_credit_fields(self):
        _, source = load_suite("ontogenybench")
        who = load_json(source / "data" / "PROVENANCE.json")["files"]["22_who_efw.tsv"]
        with TemporaryDirectory() as tmp:
            export_blind_packets(Path(tmp), ["ontogenybench"])
            dest = Path(tmp) / "ontogenybench"
            self.assertFalse((dest / "data" / "PROVENANCE.json").exists())
            credit = (dest / "ATTRIBUTION.txt").read_text(encoding="utf-8")
            self.assertIn("Kiserud", credit)
            self.assertEqual(credit.splitlines(), [who[k] for k in (
                "attribution", "table", "license", "license_url", "extraction"
            )])

    def test_all_observed_tasks_keep_inline_credits(self):
        with TemporaryDirectory() as tmp:
            export_round("observed-credits", Path(tmp), ["observed"])
            packet = load_json(Path(tmp) / "blind_tasks.json")
            self.assertEqual(len(packet["tasks"]), 4)
            for task in packet["tasks"]:
                credits = json.dumps(task["observations"]["attribution"])
                self.assertIn("https://doi.org/", credits, task["id"])
                self.assertTrue("licenses/by/" in credits or "terms-of-use/" in credits, task["id"])
