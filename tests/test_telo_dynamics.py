"""Synthetic checks for the exploratory human fibroblast forecasts."""

import json
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy"):
    import numpy as np

    from biotwinbench.simulators import telomere_dynamics as sim
    from studies.telomere import evaluate, extra, sources


def series():
    return [
        {
            "line": str(i),
            "part": "2",
            "visits": [
                {
                    "p": j,
                    "day": 2 * j,
                    "div": j * 1.2,
                    "assays": [1.5 - 0.04 * j + 0.01 * i, i + j, 0.4 - 0.01 * j],
                    "rna": [0.1 * (i + k) * j + 0.001 * k * j**2 for k in range(5)],
                }
                for j in range(1, 12)
            ],
        }
        for i in range(4)
    ]


@unittest.skipUnless(find_spec("numpy"), "Needs science extra")
class TestTeloDynamics(unittest.TestCase):
    def test_line_series_mass(self):
        groups = [("a", 1), ("a", 1), ("a", 2), ("b", 3)]
        np.testing.assert_allclose(sim.weights(groups), [0.125, 0.125, 0.25, 0.5])

    def test_intercept_only(self):
        rule = sim.train(np.zeros((3, 0)), [2, 4, 6], [("a", 1), ("a", 1), ("b", 2)])
        self.assertAlmostEqual(rule([])[0], 4.5)

    def test_rejects_duplicate_gene(self):
        with self.assertRaises(ValueError):
            sources.abundance(
                iter([["name", "id"], ["TERF1", "1"], ["TERF1", "1"]]), 0, 1
            )

    def test_missing_assay_cannot_use_later_rna(self):
        visits = series()[0]["visits"]
        for v in visits[:7]:
            v["rna"] = None
        self.assertIsNone(sim.signal_state(visits[:7], 3))
        self.assertIsNone(sim.signal_state(visits[:8], 3))

    def test_physical_held_line_has_no_role_in_fit(self):
        rows = sim.physical_series(series(), 0)
        amended = [(g, x, y + int(g[0] == "0")) for g, x, y in rows]
        a = sim.physical_folds(rows, sim.PANEL_NAMES)
        b = sim.physical_folds(amended, sim.PANEL_NAMES)
        test = np.array([g[0] == "0" for g, _, _ in rows])
        for k in a:
            np.testing.assert_allclose(a[k][test], b[k][test] + 1, atol=1e-10)

    def test_no_reused_line(self):
        with self.assertRaises(ValueError):
            extra.filtered_fit(series(), series()[:1])

    def test_masked_second_reading(self):
        d = series()
        ext = deepcopy([v["rna"] for v in d[0]["visits"][:4]])
        a = evaluate.panels(d, {"s": ext})["s"]
        ext[1][0] += 100
        b = evaluate.panels(d, {"s": ext})["s"]
        for k, row in a["missing"].items():
            self.assertEqual(
                row["by_panel"]["shelterin"], b["missing"][k]["by_panel"]["shelterin"]
            )
        self.assertNotEqual(a["full"]["last"], b["full"]["last"])

    def test_recursion_no_teacher_forcing(self):
        rule = sim.Transition(np.array([1.0]), np.array([[0.5]]))
        model = sim.PanelDynamics((0,), rule, None, None)
        np.testing.assert_allclose(model.rollout([1], [5], 2), [8, 10.5])

    def test_only_target_can_be_masked(self):
        model = sim.dynamics(series(), (0, 2))
        with self.assertRaises(ValueError):
            model.rollout([0, 1, 2], [1, 2, np.nan], 2)
        with self.assertRaises(ValueError):
            model.rollout([0, 1, 2], [np.inf, 2, 0], 2)

    def test_filter_known_slope_and_invalid_history(self):
        f = sim.SignalFilter("p", -np.log(2))
        readings = [(1, 1, 4), (2, 3, 2)]
        self.assertAlmostEqual(f.forecast(readings, 1), 1.0)
        for invalid in (readings[::-1], readings[:1], [(1, 1, 0), (2, 2, 1)]):
            with self.assertRaises(ValueError):
                f.forecast(invalid, 1)

    def test_prefix_forecast_and_long_window_match(self):
        train = series()
        line = train.pop()
        model = sim.TelomereForecast.calibrate(train, (5, 9))
        visits = line["visits"]
        forecast = model.predict(visits[:2], 5)
        for v in visits[2:]:
            v["rna"] = [600] * 5
            v["assays"] = [20, 30, 40]
            v["div"] = 50
        _, x, h, y, _ = next(sim.windows([line], (5, 9)))
        self.assertEqual(y, 20)
        self.assertEqual(forecast, model.from_state(x, h))
        with self.assertRaises(ValueError):
            model.predict(visits[:2], 2)

    def test_proliferation_not_used_by_four_panel_fit(self):
        train = series()
        visits = train.pop()["visits"][:3]
        model = sim.TelomereForecast.calibrate(train, (1, 4))
        original = model.predict(visits, 2)
        visits[-1]["rna"][4] += 100
        changed = model.predict(visits, 2)
        self.assertEqual(original["linked"], changed["linked"])
        self.assertEqual(original["history"], changed["history"])


class Archive(unittest.TestCase):
    def test_archive_matches_specificity_replay(self):
        path = Path(__file__).resolve().parents[1] / "studies/telomere/results.json"
        report = json.loads(path.read_text())
        for gap, h in report["horizon"].items():
            r = report["specificity"][gap]["history"]
            self.assertAlmostEqual(h["all"]["scores"]["cycling"]["mse"], r["cycling"])
            self.assertAlmostEqual(h["all"]["scores"]["history"]["mse"], r["mse"])
            self.assertEqual(len(r["matched_mse"]), 99)
            self.assertEqual(
                sum(x <= r["cycling"] for x in r["matched_mse"]), r["matched_as_good"]
            )
