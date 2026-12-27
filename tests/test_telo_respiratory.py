"""Synthetic verification and aggregate regression tests. No source records."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biotwinbench.simulators import telomere_respiratory as m
from studies.telomere.respiratory import audit, checks, comet, demo, evaluate, sources


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(43)
        self.study = m.Study(
            self.rng.normal(size=(35, 2)),
            self.rng.normal(size=(35, 7)),
            self.rng.permutation(35),
            np.ones(35),
        )

    def test_censoring(self):
        st = m.Study(
            np.zeros((5, 2)),
            np.zeros((5, 7)),
            np.array([4, 1, 2, 2, 3]),
            np.array([0, 0, 1, 1, 1]),
        )
        self.assertEqual(set(zip(st.i, st.j)), {(2, 0), (2, 4), (3, 0), (3, 4), (4, 0)})
        np.testing.assert_equal(st.weights(np.array([2, 0, 0, 3, 4])), [0, 0, 6, 12, 8])

    def test_invalid_studies(self):
        for flags in ([1, 2], [0, 0], [0, 1]):
            with self.assertRaises(ValueError):
                m.Study(
                    np.zeros((2, 2)), np.zeros((2, 7)), np.arange(2), np.array(flags)
                )

    def test_features_blind(self):
        st = self.study
        other = m.Study(st.demo, st.panels, 35 - st.time, st.status)
        np.testing.assert_equal(other.features("link"), st.features("link"))

    def test_link(self):
        st = self.study
        cols = st.features("link")
        np.testing.assert_equal(cols[:, :-1], st.features("add"))
        np.testing.assert_allclose(
            cols[:, -1], m.standardize(st.panels[:, 5] * st.panels[:, 6])
        )
        self.assertEqual(st.features("flex").shape, (35, 36))
        np.testing.assert_equal(st.features("flex_link")[:, :-1], st.features("flex"))

    def test_shuffle_main_effects(self):
        st = self.study
        cols = st.features("link", permutation=self.rng.permutation(35))
        np.testing.assert_equal(cols[:, :-1], st.features("add"))
        self.assertFalse(np.allclose(cols[:, -1], st.features("link")[:, -1]))

    def test_ablations(self):
        for mode, index in [("no_polymerase", 8), ("no_shelterin", 7)]:
            np.testing.assert_equal(
                self.study.features(mode),
                np.delete(self.study.features("add"), index, axis=1),
            )

    def test_rank(self):
        self.assertIsNone(sources.rank_probe([0, 1, np.nan]))
        self.assertIsNone(sources.rank_probe([1] * 30))
        v = sources.rank_probe([np.nan, 1, 1, *range(2, 19)])
        self.assertEqual(v[0], 0)
        self.assertEqual(v[2], v[1])
        self.assertLess(v[1], v[3])

    def test_gene_omission(self):
        st = self.study
        raw = (
            np.column_stack([st.demo, st.time, st.status]),
            {g: self.rng.normal(size=35) for g in sorted(sources.GENES)},
            {},
        )
        x = sources.study(raw).panels
        y = sources.study(raw, "POLE").panels
        np.testing.assert_equal(x[:, :6], y[:, :6])
        self.assertGreater(np.std(x[:, 6] - y[:, 6]), 0)

    def test_solver(self):
        x = self.study.pairs("link")
        w = self.rng.integers(0, 3, len(x))
        np.testing.assert_allclose(
            m.fit(x, w, 0.1), audit.solve(np.repeat(x, w, axis=0), 0.1), atol=1e-7
        )

    def test_folds(self):
        st = self.study
        design = m.build([st], "link")
        with patch.object(m, "fit", wraps=m.fit) as solver:
            coef, p = m.tune(design)
        self.assertIn(p, m.PENALTIES)
        for i in range(5):
            valid = st.folds != i
            keep = valid[st.i] & valid[st.j]
            for call in solver.call_args_list[i * 6 : i * 6 + 6]:
                np.testing.assert_equal(call.args[0], st.pairs("link")[keep])
        np.testing.assert_allclose(
            coef, audit.solve(audit.table(st, True), p), atol=1e-7
        )

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            m.tune(m.build([self.study], "add"), [np.zeros(35)])

    def test_separate_controls(self):
        c = checks.columns(self.study, np.ones(35), self.rng.normal(size=(35, 6)))
        np.testing.assert_equal(c["six_link"][:, :-1], c["six_main"])
        np.testing.assert_equal(c["six_main"][:, :-2], c["six"])

    def test_subsequent_decline(self):
        x = np.zeros((35, 2, 8))
        x[:, 1, 7] = np.arange(35)
        y = np.zeros((35, 3, 2))
        y[:, 2, 0] = -np.arange(35)
        y[:, 2, 1] = np.arange(35)
        result = comet.evaluate((x, y), {"link": np.eye(10)[-1]})
        self.assertEqual(result["baseline"]["FVC"]["scores"]["link"]["c"], 0.5)
        for key, expected in [("FVC", 1.0), ("DLCO", 0.0)]:
            self.assertEqual(
                result["early_change"][key]["scores"]["link"]["c"], expected
            )

    def test_plan(self):
        checks.verify()
        with tempfile.TemporaryDirectory() as d, patch.object(sources, "HERE", Path(d)):
            (Path(d) / "PLAN.md").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed plan"):
                sources.fetch(Path(d))

    def test_criteria(self):
        report = json.loads((sources.HERE / "results.json").read_text())
        for name in ["27957", "93606"]:
            row = report[name]
            self.assertEqual(row["criteria"], evaluate.decision(row))
            self.assertFalse(row["criteria"]["product"])
            self.assertFalse(row["criteria"]["uncertainty"])
            self.assertLess(row["gain"]["immune"], 0)

    def test_demo(self):
        self.assertEqual((sources.HERE / "demo.html").read_text(), demo.render())
        self.assertIn('aria-pressed="true">Separate terms', demo.render())
