"""Public, offline aging leaderboard report tests."""

import json
import unittest

from biotwinbench.challenge.aging_board_view import render


def fixture():
    def row(name, matches):
        cases = {}
        for i, organ in enumerate(("renal", "pulmonary", "renal", "cardiovascular")):
            correct = i < matches
            cases[f"case-{i}"] = {
                "organ": organ,
                "age": 40 + 10 * i,
                "correct": correct,
                "score": (40 if correct else 0) + 60 / (1 + i),
                "recovery_error_pp": 5 * i,
                "persistent_error_pp": 0.1 * i,
                "unused": "hidden case metadata",
            }
        return {
            "model": name,
            "correct": matches,
            "score": sum(c["score"] for c in cases.values()) / 4,
            "recovery_mae_pp": 7.5,
            "persistent_mae_pp": 0.15,
            "cases": cases,
            "unused": "hidden row metadata",
        }

    return {
        "packet_id": "packet-1",
        "n": 4,
        "models": [row("Model A", 1), row("Model B", 3)],
        "controls": [row("Reference", 4)],
    }


def embedded(html):
    data = html.split('<script type="application/json" id="data">', 1)[1]
    return json.loads(data.split("</script>", 1)[0])


class AgingBoardViewTest(unittest.TestCase):
    def test_separate_leaderboard_and_controls(self):
        results = fixture()
        html = render(results)
        data = embedded(html)
        self.assertEqual([r["model"] for r in data["models"]], ["Model B", "Model A"])
        self.assertEqual(data["controls"][0]["model"], "Reference")
        self.assertEqual(data["models"][0]["cases"]["case-2"]["organ"], "renal")
        self.assertEqual(results["models"][0]["model"], "Model A")
        self.assertNotIn("hidden case metadata", html)
        self.assertNotIn("hidden row metadata", html)
        self.assertIn("default-src 'none'", html)
        self.assertIn("Aging recovery leaderboard", html)

    def test_model_and_packet_names_are_inert(self):
        results = fixture()
        name = "</script><script>unexpected()</script>"
        results["packet_id"] = name
        results["models"][0]["model"] = name
        html = render(results)
        self.assertNotIn(name, html)
        self.assertEqual(embedded(html)["models"][1]["model"], name)
        self.assertEqual(embedded(html)["packet_id"], name)

    def test_one_group(self):
        for group in ("models", "controls"):
            results = fixture()
            results[group] = []
            self.assertEqual(embedded(render(results))[group], [])

    def test_mismatched_case_sets(self):
        results = fixture()
        cases = results["controls"][0]["cases"]
        cases["case-0"]["organ"] = "pulmonary"
        with self.assertRaisesRegex(ValueError, "same packet"):
            render(results)
        cases.pop("case-0")
        with self.assertRaisesRegex(ValueError, "same packet"):
            render(results)
