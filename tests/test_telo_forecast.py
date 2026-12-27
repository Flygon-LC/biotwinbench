"""Check the exploratory TeloBench comparison against the frozen passage archive."""

import json
import unittest
from statistics import fmean

from scripts.telo_forecast import LINES, ROOT, archive, control_centers, controls, replay


class TelomereForecast(unittest.TestCase):
    def test_same_change_at_each_passage_and_no_self_in_other_five(self):
        _, packet = archive.public_inputs(ROOT)
        pred = controls(packet)["persistence"]
        early = packet["early"]
        levels = {k: pred[k][23]["center"]["telomere"] for k in LINES}
        pred["B"][25]["center"]["telomere"] += 0.30
        result = control_centers(early, pred)
        for k in LINES:
            self.assertAlmostEqual(result["pooled"][k][25], levels[k] + 0.05)
            self.assertAlmostEqual(result["pooled"][k][26], levels[k])
            self.assertAlmostEqual(
                result["other_five"][k][25], levels[k] + (0 if k == "B" else 0.06)
            )
        self.assertAlmostEqual(result["last_assay"]["B"][23], 0.41)

    def test_scoring_and_omissions(self):
        best, rows = replay()
        self.assertEqual(best, "grok")
        saved = json.loads((ROOT / "predictions.json").read_text())
        for name, data in saved.items():
            self.assertEqual(rows[name]["windows"], 13)
            self.assertAlmostEqual(
                rows[name]["wis"], data["primary"]["by_feature"]["telomere"]
            )
            self.assertAlmostEqual(rows[name]["mae"], data["diagnostics"]["mae"]["telomere"])
        self.assertAlmostEqual(rows["flat"]["mae"], rows["persistence"]["mae"])
        self.assertAlmostEqual(rows["pooled"]["mae"], 0.0848330202)
        for key, r in rows.items():
            self.assertAlmostEqual(r["wis"], fmean(r["by_line"].values()), msg=key)
            for k in LINES:
                self.assertAlmostEqual(
                    r["omit"][k], fmean(r["by_line"][j] for j in LINES if j != k)
                )
