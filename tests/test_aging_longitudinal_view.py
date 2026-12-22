"""Check the offline longitudinal viewer against the published group summaries."""

import json
import unittest
from pathlib import Path

from biotwinbench.simulators.aging_longitudinal_view import render


def embedded(html):
    script = html.split('<script id="data" type="application/json">', 1)[1]
    return json.loads(script.split("</script>", 1)[0])


class LongitudinalViewTest(unittest.TestCase):
    def setUp(self):
        archive = Path(__file__).resolve().parents[1] / "evals/aging_longitudinal.json"
        self.report = json.loads(archive.read_text(encoding="utf-8"))

    def test_visit_data_and_sensitivity(self):
        self.report["metadata"] = "unused"
        series = self.report["series"]
        series[0]["participants"] = ["unused"]
        series[0]["points"][0]["predictions"]["experimental"] = "unused"
        html = render(self.report)
        self.assertNotIn("unused", html)
        data = embedded(html)
        self.assertEqual(len(data["series"]), len(series))
        for row, source in zip(data["series"], series):
            for key in ("id", "study", "label", "age", "deficit", "sample", "source"):
                self.assertEqual(row[key], source[key])
            self.assertEqual([p["day"] for p in row["points"]], source["days"])
            for point, expected in zip(row["points"], source["points"]):
                for key in ("anchor", "observed", "sensitivity"):
                    self.assertEqual(point[key], expected[key])
                for key in ("original", "combined", "exponential", "flat", "full"):
                    self.assertEqual(
                        point["predictions"][key], expected["predictions"][key]
                    )
                if row["study"] == "Skiles":
                    self.assertEqual(
                        point["visit_mean_observed"], expected["visit_mean_observed"]
                    )
        self.assertEqual(data["supplement"], self.report["supplement"])

    def test_separate_directions_and_site_flows(self):
        comparisons = self.report["senescence"]
        comparisons[0]["young"]["records"] = ["unused"]
        self.report["evidence"][0]["records"] = ["unused"]
        html = render(self.report)
        self.assertNotIn("unused", html)
        data = embedded(html)
        self.assertEqual(len(data["senescence"]), len(comparisons))
        for row, source in zip(data["senescence"], comparisons):
            for key in ("feedback", "timing", "loss", "day", "observed", "predicted"):
                self.assertEqual(row[key], source[key])
            for key in ("older_minus_young_pp", "uninjured_older_minus_young_pp"):
                self.assertEqual(row[key], source[key])
            for group in ("young", "older"):
                for key in ("change_pp", "arrest_pp", "removal_pp", "replacement_pp"):
                    self.assertEqual(row[group][key], source[group][key])
        self.assertEqual(len(data["evidence"]), len(self.report["evidence"]))
        for row, source in zip(data["evidence"], self.report["evidence"]):
            for key in ("study", "finding", "limit", "source"):
                self.assertEqual(row[key], source[key])

    def test_offline_accessible_and_inert_labels(self):
        label = "</script><script>alert('unsafe')</script>"
        self.report["series"][0]["label"] = label
        self.report["evidence"][0]["finding"] = label
        html = render(self.report)
        self.assertNotIn(label, html)
        self.assertEqual(embedded(html)["series"][0]["label"], label)
        self.assertEqual(embedded(html)["evidence"][0]["finding"], label)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("script src=", html)
        self.assertNotIn("innerHTML", html)
        self.assertIn('role="img"', html)
        self.assertIn('role="status"', html)
        self.assertIn('scope="col"', html)

    def test_reject_unsafe_study_links(self):
        for key in ("series", "evidence"):
            with self.subTest(key=key):
                row = self.report[key][0]
                source = row["source"]
                row["source"] = "javascript:alert(1)"
                with self.assertRaisesRegex(ValueError, "study link"):
                    render(self.report)
                row["source"] = source

    def test_invalid_measurements(self):
        series = self.report["series"][0]
        visit = series["points"][0]
        rows = self.report["senescence"]
        for obj, key, bad in (
            (series, "deficit", 0),
            (visit, "observed", float("nan")),
            (visit, "day", -1),
            (visit, "anchor", 1),
            (visit["sensitivity"], "original", "missing"),
            (visit["predictions"], "combined", float("inf")),
            (rows[0], "predicted", "unknown"),
            (rows[0], "uninjured_older_minus_young_pp", float("inf")),
            (rows[0]["older"], "change_pp", False),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = bad
                with self.assertRaises(ValueError):
                    render(self.report)
                obj[key] = old
        series["points"].clear()
        with self.assertRaisesRegex(ValueError, "visit"):
            render(self.report)
