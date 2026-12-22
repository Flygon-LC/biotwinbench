"""Prospective CLI fixtures use simulated aggregate questions and an in-process test clock."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from biotwinbench.discovery import prospective as p


class ProspectiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "round"
        self.common = {"protocol": p.PROTOCOL, "round_id": "fixture"}
        self.source = {"source_id": "synthetic-source"}
        clock = patch.object(p, "_now", return_value=datetime(2028, 1, 1, tzinfo=UTC))
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        questions = {
            "A": {"question": "Aggregate slope positive?", "baseline": 0.6},
            "B": {"question": "Aggregate slope above 1?", "baseline": 0.6},
        }
        self.reg = {
            **self.common,
            **self.source,
            "questions": questions,
            "cutoff": "2028-02-01T00:00:00Z",
            "release_after": "2028-03-01T00:00:00Z",
        }

    def _register(self):
        registered = p.append(self.folder, "register", self.reg)
        return {
            **self.common,
            "registration": registered["receipt"],
            "forecaster": "simulation",
            "probabilities": {"A": 0.8, "B": 0.2},
        }

    def _resolve(self, pred):
        frozen = p.append(self.folder, "freeze", pred)
        self.clock.return_value = datetime(2028, 3, 5, tzinfo=UTC)
        return {
            **self.common,
            **self.source,
            "freeze": frozen["receipt"],
            "as_of": "2028-03-01T01:00:00+01:00",
            "outcomes": {"A": 1, "B": 0},
        }

    def test_cli_complete_panel(self):
        def invoke(action, body):
            src = self.folder.parent / "input.json"
            src.write_text(json.dumps(body))
            with redirect_stdout(io.StringIO()) as buf:
                p.main([action, str(self.folder), str(src)])
            return json.loads(buf.getvalue())

        registration = invoke("register", self.reg)
        frozen = invoke(
            "freeze",
            {
                **self.common,
                "registration": registration["receipt"],
                "forecaster": "demo",
                "probabilities": {"A": 0.8, "B": 0.2},
            },
        )
        self.clock.return_value = datetime(2028, 3, 5, tzinfo=UTC)
        report = invoke(
            "resolve",
            {
                **self.common,
                **self.source,
                "freeze": frozen["receipt"],
                "as_of": "2028-03-05T00:00:00Z",
                "outcomes": {"A": 1, "B": 0},
            },
        )
        self.assertEqual(report, p.verify(self.folder, witness=frozen["receipt"]))
        metrics = report["scores"]["paired_metrics"]
        self.assertAlmostEqual(report["scores"]["full_panel_brier"], 0.04)
        self.assertAlmostEqual(metrics["baseline_brier"], 0.26)
        self.assertAlmostEqual(metrics["skill"], 1 - 0.04 / 0.26)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["agreement_with_baseline"], 0.5)
        self.assertEqual(sum(b["n"] for b in metrics["reliability"]), 2)

    def test_cannot_rewrite_or_backdate(self):
        pred = self._register()
        self.clock.return_value = datetime(2028, 2, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            p.append(self.folder, "freeze", pred)
        self.assertFalse((self.folder / "freeze.json").exists())
        self.clock.return_value = datetime(2028, 1, 15, tzinfo=UTC)
        p.append(self.folder, "freeze", pred)
        with self.assertRaises(ValueError):
            p.append(self.folder, "freeze", pred)
        self.clock.return_value = datetime(2028, 1, 10, tzinfo=UTC)
        with self.assertRaises(ValueError):
            p.verify(self.folder)

    def test_no_imputation(self):
        self.reg["questions"]["A"]["baseline"] = 1
        pred = self._register()
        pred["probabilities"]["B"] = None
        out = self._resolve(pred)
        out["outcomes"].pop("B")
        summary = p.append(self.folder, "resolve", out)["scores"]
        self.assertEqual(summary["paired_coverage"], 0.5)
        self.assertIsNone(summary["full_panel_brier"])
        self.assertIsNone(summary["paired_metrics"]["skill"])
        self.assertEqual(summary["missing_outcomes"], ["B"])
        self.assertEqual(summary["missing_predictions"], ["B"])

    def test_no_common_outcomes(self):
        pred = self._register()
        pred["probabilities"].pop("A")
        out = self._resolve(pred)
        out["outcomes"]["B"] = None
        summary = p.append(self.folder, "resolve", out)["scores"]
        self.assertEqual(summary["paired"], 0)
        self.assertIsNone(summary["paired_metrics"])

    def test_bad_fields_receipts_versions_and_dates(self):
        for cutoff in ("2028-01-01T00:00:00Z", "2028-02-01", "2028-03-01T00:00:00Z"):
            with self.assertRaises(ValueError):
                p.append(self.folder, "register", {**self.reg, "cutoff": cutoff})
        pred = self._register()
        for delta in (
            {"probabilities": {"A": True}},
            {"probabilities": {"A": 1.01}},
            {"probabilities": {"X": 0.3}},
            {"registration": "wrong"},
            {"round_id": "another"},
            {"protocol": "future"},
            {"outcomes": {}},
        ):
            with self.assertRaises(ValueError):
                p.append(self.folder, "freeze", {**pred, **delta})
        out = self._resolve(pred)
        for delta in (
            {"as_of": "2028-02-28T00:00:00Z"},
            {"as_of": "2028-04-01T00:00:00Z"},
            {"source_id": "other"},
            {"outcomes": {"other": 1}},
            {"outcomes": {"A": True}},
            {"freeze": "old"},
            {"protocol": "old"},
        ):
            with self.assertRaises(ValueError):
                p.append(self.folder, "resolve", {**out, **delta})
        self.assertFalse((self.folder / "resolve.json").exists())

    def test_tamper_duplicate_and_external_receipt(self):
        out = self._resolve(self._register())
        p.append(self.folder, "resolve", out)
        with self.assertRaises(ValueError):
            p.verify(self.folder, "wrong")
        source = self.folder / "register.json"
        content = source.read_text()
        source.write_text(content.replace("positive", "negative"))
        with self.assertRaises(ValueError):
            p.verify(self.folder)
        source.write_text('{"stage":"register","stage":"register"}')
        with self.assertRaises(ValueError):
            p.verify(self.folder)
        source.unlink()
        with self.assertRaises(ValueError):
            p.verify(self.folder)
