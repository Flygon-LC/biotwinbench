"""Temporary paired blind panels, including real sessions and cold archive replay."""

import gzip
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from biotwinbench.discovery import panel
from biotwinbench.discovery.rounds import LIVE, index, play, read, write


class TestDiscoveryPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.template = Path(tmp.name) / "panel"
        cls.info = panel.prepare(cls.template, ["alpha", "beta"])
        cls.plan = index(cls.template / "round")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "panel"
        self.archive = Path(tmp.name) / "retired"
        shutil.copytree(self.template, self.root)

    def submit(self, model, tasks):
        """Use known answers for the test fixture, including both live protocols."""
        folder = self.root / "operator" / model
        answers = {}
        for task in tasks:
            answer = read(folder / "private" / f"{task}.json")["reference"]
            suite = self.plan["tasks"][task]["suite"]
            if suite in LIVE:
                if suite == "marathon":
                    actions = answer["actions"]
                else:
                    actions = [{"probe": x} for x in answer["probes"]]
                    actions.append({"submit": {k: answer[k] for k in ("mix", "predictions")}})
                stream = io.StringIO("".join(json.dumps(a) + "\n" for a in actions))
                out = io.StringIO()
                play(folder, task, stream, out)
                self.assertEqual(json.loads(out.getvalue().splitlines()[-1])["answer"], answer)
            answers[task] = {"answer": answer, "confidence": 1.0}
        write(
            self.root / model / "submission.json", {"packet_id": self.plan["packet_id"], "answers": answers}
        )

    def exclude(self, reasons):
        path = self.root / "plan.json"
        path.write_text(json.dumps({**read(path), "exclusions": reasons}))

    def test_prepare_and_complete_replay(self):
        self.assertEqual(self.info["instances"], 100)
        self.assertEqual(self.plan["mode"], "blind")
        for model in ("alpha", "beta"):
            self.assertEqual(index(self.root / "operator" / model), self.plan)
            self.submit(model, self.plan["tasks"])
        extras = [
            "alpha/notes.txt",
            "round/private/extra.json",
            "round/public/extra.json",
            "operator/beta/private/extra.receipt",
        ]
        for path in extras:
            (self.root / path).write_text("unrelated workspace file")
        result = panel.retire(self.root, self.archive)
        self.assertTrue(result["complete"])
        self.assertEqual(result["ceiling"], "exceeded")
        for row in result["models"].values():
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["summary"]["passed"], 100)
            self.assertIsNone(row["summary"]["composite_100"])
            self.assertEqual([d["slot"] for d in row["draws"]], [21, 23, 25, 27, 29])
        with gzip.open(self.archive / "retired.json.gz") as stream:
            files = json.load(stream)
        self.assertTrue(set(extras).isdisjoint(files))
        self.assertIn("operator/beta/private/marathon-21-A.receipt", files)
        shutil.rmtree(self.root)
        self.assertEqual(panel.replay(self.archive), result)
        result["models"]["alpha"]["draws"][0]["passed"] -= 1
        (self.archive / "results.json").write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, "changed on replay"):
            panel.replay(self.archive)

    def test_incomplete_panel_uses_fixed_denominator_and_strict_cutoff(self):
        static = [t for t, meta in self.plan["tasks"].items() if meta["suite"] not in LIVE and "-21-" in t]
        self.submit("alpha", static[:5])
        with self.assertRaisesRegex(ValueError, "Waiting for submissions"):
            panel.result(self.root)
        self.assertFalse((self.root / "operator/alpha/private/graded.json").exists())
        self.assertFalse((self.root / "round/private/panel-seal.json").exists())
        self.submit("beta", static[:6])
        report = panel.result(self.root)
        self.assertFalse(report["complete"])
        self.assertEqual(report["ceiling"], "exceeded")
        alpha = report["models"]["alpha"]
        self.assertEqual(alpha["status"], "incomplete")
        self.assertEqual(alpha["summary"]["missing"], 95)
        self.assertEqual(alpha["draws"][0], {"slot": 21, "n": 20, "valid": 5, "passed": 5})
        self.exclude({"beta": "changed after feedback"})
        with self.assertRaisesRegex(ValueError, "already frozen"):
            panel.result(self.root)

    def test_excluded_result_preserved_and_omitted_from_ceiling(self):
        static = [t for t, meta in self.plan["tasks"].items() if meta["suite"] not in LIVE and "-21-" in t]
        self.submit("alpha", static[:5])
        self.submit("beta", static[:6])
        self.exclude({"beta": "prior exposure"})
        report = panel.result(self.root)
        self.assertEqual(report["ceiling"], "inconclusive")
        self.assertEqual(report["models"]["beta"]["status"], "excluded")
        self.assertEqual(report["models"]["beta"]["draws"][0]["passed"], 6)

    def test_missing_excluded_model_can_be_retired_without_an_answer_file(self):
        self.exclude({"beta": "provider unavailable"})
        self.submit("alpha", ["future-21-A", "blackbox-21-A"])
        (self.root / "operator/alpha/private/blackbox-21-A.receipt").write_text("{")
        result = panel.retire(self.root, self.archive)
        self.assertEqual(result["models"]["beta"]["reason"], "provider unavailable")
        model = result["models"]["alpha"]
        self.assertEqual(model["tasks"]["blackbox-21-A"][0], "no_matching_receipt")
        self.assertEqual(model["summary"]["valid"], 1)
        self.assertEqual(result["ceiling"], "inconclusive")
        self.assertEqual(panel.replay(self.archive), result)

    def test_reject_different_keys_and_wrong_submission_packet(self):
        path = self.root / "operator/beta/private/index.json"
        original = read(path)
        altered = read(path)
        altered["keys"]["future-21-A"] = "changed"
        path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "Different packets or keys"):
            panel.result(self.root)
        path.write_text(json.dumps(original))
        write(self.root / "beta/submission.json", {"packet_id": "other", "answers": {}})
        with self.assertRaisesRegex(ValueError, "packet"):
            panel.result(self.root)

    def test_exact_decisions_and_portable_float_replay(self):
        self.assertTrue(panel._matches({"metric": [0.7]}, {"metric": [0.7 + 1e-15]}))
        self.assertFalse(panel._matches(0.7, 0.7000001))
        self.assertFalse(panel._matches(True, 1))
        self.assertFalse(panel._matches([3, 4], [3]))

    def test_invalid_panel_metadata(self):
        for models in (["one"], ["x", "x"], ["a", "../outside"], ["operator", "b"]):
            with self.assertRaises(ValueError):
                panel.validate_models(models)
        for reasons in ({"alpha": " "}, {"other": "missing"}, {"beta": 3}, []):
            self.exclude(reasons)
            with self.assertRaisesRegex(ValueError, "exclusions"):
                panel.result(self.root)
