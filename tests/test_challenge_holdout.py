"""Synthetic unit fixtures only. No private records belong in this checkout."""

import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from biotwinbench.challenge.holdout import main, run


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.table, self.folder, self.answer = root / "data.json", root / "round", root / "answer.json"
        self.packet = self.folder / "public" / "blind_tasks.json"
        self.rows = [
            {"group": f"g_{g:016x}", "split": "train" if g < 3 else "test",
             "x": {"prior_mean": v}, "response": y}
            for g, v, y in ((1, .1, .4), (2, .2, .8), (4, .5, .7331), (3, .4, .6112), (4, .3, .9256))
        ]
        self.write_table()

    def write_table(self):
        self.table.write_text(json.dumps({"approved_aggregates": True, "rows": self.rows}))

    def export(self):
        info = run(self.table, self.folder)
        self.sub = {"packet_id": info["packet_id"],
                    "predictions": {"q000000": .9256, "q000001": .1112, "q000002": .7331}}
        self.answer.write_text(json.dumps(self.sub))

    def test_cli_disjoint_packet_and_group_balance(self):
        args = ["--table", str(self.table), "--round", str(self.folder)]
        with contextlib.redirect_stdout(io.StringIO()):
            main(["export", *args])
        raw = self.packet.read_text()
        self.assertEqual(list(self.packet.parent.iterdir()), [self.packet])
        for token in ('"group"', "g_0000", ".7331", ".9256", ".6112", "sha256", "approved_aggregates"):
            self.assertNotIn(token, raw)
        packet = json.loads(raw)
        self.assertEqual([r["x"][0] for r in packet["test"]], [.3, .4, .5])
        self.answer.write_text(json.dumps({"packet_id": packet["packet_id"],
            "predictions": {"q000000": .9256, "q000001": .1112, "q000002": .7331}}))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["score", *args, "--submission", str(self.answer)])
        result = json.loads(out.getvalue())
        self.assertAlmostEqual(result["mae"], .25)
        self.assertAlmostEqual(result["rmse"], math.sqrt(.125))
        self.assertAlmostEqual(result["median_baseline_mae"], (.0112 + (.3256 + .1331) / 2) / 2)
        self.assertEqual(set(result), {"mae", "rmse", "median_baseline_mae", "test_rows", "packet_id"})

    def test_no_outcome_or_private_group_side_channel(self):
        self.export()
        original = self.packet.read_bytes()
        with self.assertRaises(FileExistsError):
            run(self.table, self.folder)
        self.rows[2]["response"] = .0561
        self.rows[3]["group"] = "g_aaaabbbbccccdddd"
        self.rows.reverse()
        self.write_table()
        with self.assertRaisesRegex(ValueError, "Changed"):
            run(self.table, self.folder, self.answer)
        other = self.folder.parent / "other"
        run(self.table, other)
        self.assertEqual(original, (other / "public" / self.packet.name).read_bytes())

    def test_bad_input_rejected_before_export(self):
        bad = [
            {"group": self.rows[0]["group"]}, {"group": "private"}, {"split": "unknown"},
            {"x": self.rows[0]["x"]}, {"x": {"response": .2}}, {"x": {"prior_mean": float("nan")}},
            {"x": {"baseline_mean": .31}}, {"tag": "private"}, {"response": True}, {"response": -1},
        ]
        for changes in bad:
            with self.subTest(changes=changes):
                original = self.rows[2]
                self.rows[2] = original | changes
                self.write_table()
                with self.assertRaises(ValueError):
                    run(self.table, self.folder)
                self.assertFalse(self.folder.exists())
                self.rows[2] = original
        for row in self.rows[2:]:
            row["x"]["prior_mean"] = row["response"]
        self.write_table()
        with self.assertRaisesRegex(ValueError, "copies"):
            run(self.table, self.folder)
        self.table.write_text(self.table.read_text().replace("true", "false"))
        with self.assertRaisesRegex(ValueError, "approved"):
            run(self.table, self.folder)

    def test_reject_bad_answers_and_packet_edits(self):
        self.export()
        for value in (True, "1", float("nan"), float("inf"), -1, 1.01, None):
            bad = copy.deepcopy(self.sub)
            bad["predictions"]["q000000"] = value
            self.answer.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                run(self.table, self.folder, self.answer)
        for bad in (self.sub | {"packet_id": "wrong"}, self.sub | {"predictions": {}},
                    self.sub | {"predictions": self.sub["predictions"] | {"other": 0}}):
            self.answer.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                run(self.table, self.folder, self.answer)
        self.answer.write_text(json.dumps(self.sub).replace('"q000000":', '"q000000": 1, "q000000":'))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            run(self.table, self.folder, self.answer)
        self.packet.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed"):
            run(self.table, self.folder, self.answer)
