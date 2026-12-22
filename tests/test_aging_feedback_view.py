"""Check the standalone feedback report against the recorded comparison."""

import json
import unittest
from pathlib import Path

from biotwinbench.simulators.aging_feedback_view import render


def embedded(html):
    script = html.split('<script id="data" type="application/json">', 1)[1]
    return json.loads(script.split("</script>", 1)[0])


class FeedbackViewTest(unittest.TestCase):
    def setUp(self):
        archive = Path(__file__).resolve().parents[1] / "evals/aging_feedback.json"
        self.report = json.loads(archive.read_text(encoding="utf-8"))

    def test_all_survey_checks_and_secondary_errors(self):
        self.report["extra"] = "unused metadata"
        self.report["telomeres"]["primary"]["records"] = ["unused records"]
        self.report["rna"]["CDKN1A"]["extra"] = "unused data"
        html = render(self.report)
        data = embedded(html)
        self.assertNotIn("unused", html)
        self.assertEqual(set(data), {"telomeres", "rna", "organs"})
        for key in ("primary", "reverse", "older", "older_reverse"):
            test = data["telomeres"][key]
            for field in (
                "fit_cycle",
                "test_cycle",
                "fit_bands",
                "bands",
                "observed",
                "counts",
                "predictions",
                "mae",
            ):
                self.assertEqual(test[field], self.report["telomeres"][key][field])
            self.assertEqual(
                "training" in test["predictions"], not key.startswith("older")
            )
        self.assertEqual(data["organs"], self.report["organs"])
        for gene in ("CDKN1A", "CDKN2A"):
            for field in ("mae", "reverse_mae"):
                self.assertEqual(
                    data["rna"][gene][field], self.report["rna"][gene][field]
                )

    def test_offline_and_inert_labels(self):
        label = "</script><script>alert('unsafe')</script>"
        organs = self.report["organs"]
        organs[label] = organs.pop(next(iter(organs)))
        html = render(self.report)
        self.assertNotIn(label, html)
        self.assertIn(label, embedded(html)["organs"])
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("script src=", html)
        self.assertNotIn("innerHTML", html)
        self.assertIn('role="img"', html)
        self.assertIn('role="status"', html)

    def test_reject_missing_decade_and_invalid_counts(self):
        test = self.report["telomeres"]["older_reverse"]
        test["counts"][0] = 0
        with self.assertRaisesRegex(ValueError, "counts"):
            render(self.report)
        test["counts"][0] = 100
        test["predictions"]["age"].pop()
        with self.assertRaisesRegex(ValueError, "age band"):
            render(self.report)

    def test_invalid_measurements_and_errors(self):
        test = self.report["telomeres"]["primary"]
        test["observed"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            render(self.report)
        test["observed"][0] = 1.1
        self.report["rna"]["CDKN2A"]["mae"]["combined"] = -0.1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            render(self.report)
