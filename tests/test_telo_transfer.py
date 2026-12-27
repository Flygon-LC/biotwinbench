"""Retrospective study checks with synthetic data and archived scores only."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy"):
    import numpy as np

    from biotwinbench.simulators.telomere_transfer import (
        DonorEnsemble,
        RelativeForecast,
        state,
    )
    from studies.telomere.transfer.evaluate import panel_refit, transfer, windows
    from studies.telomere.transfer.report import ablate


def example():
    return [
        {
            "line": str(i),
            "visits": [
                {
                    "p": j,
                    "assays": [
                        1.6 - 0.05 * j + 0.01 * i,
                        None,
                        0.6 - 0.02 * j + 0.001 * i * j,
                    ],
                }
                for j in range(8)
            ],
        }
        for i in range(4)
    ]


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class TransferChecks(unittest.TestCase):
    def setUp(self):
        self.model = RelativeForecast.fit(example())

    def test_archive_metadata(self):
        from studies.telomere.report import compare

        compare(
            {"order": ["a", "b"], "omission": None},
            {"order": ["a", "b"], "omission": None},
        )
        with self.assertRaises(ValueError):
            compare(None, "unknown")
        with self.assertRaises(ValueError):
            compare(["b", "a"], ["a", "b"])
        with self.assertRaises(ValueError):
            compare(0, None)

    def test_units_cancel(self):
        a = self.model.predict([[1, 2, 0.8], [3, 1.5, 0.7]], 2)
        b = self.model.predict([[1, 200, 0.4], [3, 150, 0.35]], 2)
        for k in a:
            self.assertAlmostEqual(100 * a[k], b[k])

    def test_missing_growth_has_no_linked_output(self):
        out = self.model.log_changes([[2, 1.3], [4, 1.2]], 2)
        self.assertNotIn("linked", out)
        self.assertEqual(
            out["local"], self.model.log_changes([[2, 1.3, 1], [4, 1.2, 5]], 2)["local"]
        )

    def test_reject_invalid_prefix(self):
        for v in (
            [[1, 1], [1, 1]],
            [[1, 0], [2, 1]],
            [[1, 1, 1, 9], [2, 2, 1, 8]],
            [[2, 1], [3, np.nan]],
        ):
            with self.assertRaises(ValueError):
                state(v, 1)
        with self.assertRaises(ValueError):
            state([[2, 1], [3, 1]], 5)
        with self.assertRaises(ValueError):
            RelativeForecast.fit(example()[:1])

    def test_does_not_use_future_growth(self):
        lines = {"x": np.array([[1, 2, 0.8], [3, 1.5, 0.7], [5, 1, 0.6]])}
        before = transfer(self.model, lines)
        lines["x"][-1, 2] = 45.0
        self.assertEqual(before, transfer(self.model, lines))

    def test_wrong_order_and_gaps(self):
        with self.assertRaises(ValueError):
            list(windows(np.array([[3, 1], [3, 2], [5, 3]])))
        self.assertEqual(list(windows(np.array([[1, 2], [3, 1], [7, 3]]))), [])

    def test_refit_holds_out_donor(self):
        lines = {
            i: np.array([[1, 2 + i, 1, 3, 4], [3, 1.5, 0.8, 4, 5], [5, 1, 0.4, 7, 8]])
            for i in range(3)
        }
        before = panel_refit(lines, True)
        lines[0][-1, 3:] = 100
        after = panel_refit(lines, True)
        for k in before:
            self.assertEqual(before[k]["by_line"][0], after[k]["by_line"][0])

    def test_peer_alignment(self):
        lines = {
            "a": np.array([[1, 1, 1], [3, 1, 1], [5, 1, 1], [7, 1, 1]]),
            "b": np.array([[3, 1, 1], [5, 1, 1], [7, 1, 1]]),
        }
        result = ablate(self.model, lines)
        # Only two forecasts have a peer covering both previous passages.
        self.assertEqual(result["peer"]["n"], 2)
        self.assertEqual(result["peer"], result["own_paired"])
        self.assertEqual(result["flat"]["n"], 3)

    def test_fixed_fit_isolates_growth(self):
        ensemble = DonorEnsemble.fit(example())
        out = ensemble.log_changes([[1, 1, 0.3], [3, 2, 0.3]], 2)
        self.assertAlmostEqual(out["smooth_growth"], out["smooth"])
        self.assertEqual(len(ensemble.members), 4)


class Scores(unittest.TestCase):
    def test_aggregates(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "studies/telomere/transfer/results.json"
        )
        data = json.loads(path.read_text())
        for key, table in data["telomere"].items():
            for s in table.values():
                self.assertAlmostEqual(
                    sum(s["by_line"].values()) / len(s["by_line"]), s["mse"]
                )
            if key in data["robustness"]:
                self.assertEqual(len(data["robustness"][key]["omit_training_gain"]), 7)
                for k, v in data["robustness"][key]["against"].items():
                    self.assertAlmostEqual(
                        100 * (1 - table["linked"]["mse"] / table[k]["mse"]),
                        v["gain_percent"],
                    )
