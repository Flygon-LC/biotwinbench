"""Offline, invented measurements for separated TRF interval forecasts."""

import json
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if find_spec("numpy"):
    import numpy as np
    from numpy.testing import assert_allclose

    from biotwinbench.simulators.telomere_gaptrf import RateModel
    from studies.telomere.gaptrf import replay, source


def table():
    rows = [
        [None, "Telomere length change (bp/PD)"],
        [None, "T1", "T2", "T3", "T4", "T5", "T5"],
    ]
    for i, n in enumerate([2] * 4 + [3] * 26 + [4] * 7 + [6]):
        rows.append([f"sample-{i}", *range(1, n + 1), *([None] * (6 - n))])
    return rows


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class TestGapTRF(unittest.TestCase):
    def test_parse_preserves_clock_and_ignores_extra_columns(self):
        rows = table()
        a = source.parse(rows)
        self.assertEqual(a.shape, (38, 3))
        self.assertEqual(np.isnan(a[:, 2]).sum(), 4)
        assert_allclose(a[4:], np.tile([1, 2, 3], (34, 1)))
        rows[-1][-3:] = [1000, 1000, 1000]
        assert_allclose(source.parse(rows), a)
        for i, j, value in [
            (1, 1, "T2"),
            (2, 0, rows[3][0]),
            (-1, 2, None),
            (-1, 1, np.inf),
        ]:
            damaged = table()
            damaged[i][j] = value
            with self.assertRaises(ValueError):
                source.parse(damaged)

    def test_checks_archive_and_rejects_bad_downloads(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                source.workbook(folder, False)
            path = Path(folder) / "source.xlsx"
            path.write_bytes(b"not the source")
            with self.assertRaisesRegex(ValueError, "checksum"):
                source.workbook(folder, True)
            self.assertEqual(path.read_bytes(), b"not the source")
        record = json.loads((replay.HERE / "results.json").read_text())
        self.assertEqual(record["workbook_sha256"], source.DIGEST)
        for name, digest in [("PLAN", replay.PLAN), ("FOLLOWUP", replay.FOLLOWUP)]:
            self.assertEqual(
                sha256((replay.HERE / f"{name}.md").read_bytes()).hexdigest(), digest
            )
        self.assertEqual(record["plan_sha256"], replay.PLAN)
        self.assertEqual(record["exploratory_followup"]["plan_sha256"], replay.FOLLOWUP)

    def test_bounds_constant_input_and_clipping(self):
        x = np.arange(10.0)
        self.assertEqual(RateModel.fit(x, -x).slope, 0)
        self.assertEqual(RateModel.fit(x, 3 * x).slope, 1)
        self.assertEqual(RateModel.fit(x, 3 * x, None).slope, 3)
        self.assertEqual(RateModel.fit(np.ones(10), x).predict(100), x.mean())
        m = RateModel.fit(x, x, robust=True)
        assert_allclose(m.predict([-10, 100]), [0.9, 8.1])
        with self.assertRaises(ValueError):
            RateModel.fit(x, x * np.nan)
        with self.assertRaises(ValueError):
            m.predict(np.nan)

    def test_altering_held_target_does_not_change_its_forecasts(self):
        x = np.array([2, 5, 4, -7, 16, -1], float)
        y = 0.25 * x - 2
        original = replay.forecasts(x, y)
        assert_allclose(original["persistence"], y, atol=1e-12)
        for i in range(len(x)):
            changed = y.copy()
            changed[i] += 600
            revised = replay.forecasts(x, changed)
            for key in original:
                self.assertEqual(revised[key][i], original[key][i])

    def test_grouped_refit_matches_explicit_repeated_rows_and_lstsq(self):
        x = np.array([2, 5, 4, -7, 16, -1], float)
        y = np.array([10, 5, 3, -6, 5, -2], float)
        weights = np.array([[2, 2, 1, 0, 1, 0], [1, 1, 0, 2, 1, 1], [0, 1, 1, 3, 1, 0]])
        xs = np.array([x, x[::-1], x * 0.25])
        batched = replay.refits(xs, y, weights)
        for inputs, counts, row in zip(xs, weights, batched):
            indices = np.repeat(np.arange(len(y)), counts)
            design = np.column_stack((np.ones(len(y)), inputs))

            def slope(idx, design=design):
                return np.linalg.lstsq(design[idx], y[idx], rcond=None)[0][1]

            errors = []
            for i in indices:
                keep = indices[indices != i]
                b = max(0.0, min(1.0, slope(keep)))
                intercept = np.mean(y[keep] - b * inputs[keep])
                errors.append(
                    [
                        intercept + b * inputs[i] - y[i],
                        y[keep].mean() - y[i],
                        inputs[i] - y[i],
                    ]
                )
            model, mean, repeat = np.mean(np.square(errors), axis=0)
            assert_allclose(
                row,
                [
                    100 * (1 - model / mean),
                    slope(indices),
                    model,
                    100 * (1 - repeat / mean),
                ],
                atol=1e-10,
            )
        with self.assertRaises(ValueError):
            replay.refits(x, y, np.array([[6, 0, 0, 0, 0, 0]]))

    def test_hindsight_bound_matches_intercept_refits(self):
        x = np.array([1, 2, 4, 5, 9], float)
        for y in (5 - x, x / 3 + 5):
            result = replay.slope_bound(x, y)
            baseline = np.mean((y - replay.forecasts(x, y)["mean"]) ** 2)
            for b in (0, 0.2, 1, 3):
                intercepts = [np.delete(y - b * x, i).mean() for i in range(len(x))]
                actual = np.mean((y - (b * x + intercepts)) ** 2) - baseline
                self.assertAlmostEqual(
                    actual, result["linear"] * b + result["square"] * b * b
                )
        self.assertEqual(replay.slope_bound(x, -x)["maximum_gain_pct"], 0)
        self.assertAlmostEqual(replay.slope_bound(x, x / 3)["maximum_gain_pct"], 100)

    def test_omission_retrains_mean_and_model(self):
        x = np.array([0, 5, -3, 6, 4], float)
        y = np.array([6, 2, -1, 7, 3], float)
        for name in ("persistence", "repeat"):
            gains = []
            for i in range(len(x)):
                a, b = np.delete(x, i), np.delete(y, i)
                score = replay.scores(replay.forecasts(a, b), b)
                gains.append(score[name]["gain_vs_mean_pct"])
            omitted = replay.omission(x, y, 1, repeat=name == "repeat")
            self.assertAlmostEqual(omitted["minimum_gain_pct"], min(gains))
            self.assertAlmostEqual(omitted["maximum_gain_pct"], max(gains))


if __name__ == "__main__":
    unittest.main()
