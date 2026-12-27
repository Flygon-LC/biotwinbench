"""Synthetic checks and public aggregate identities for the recovery study."""

import json
import unittest

import numpy as np

from biotwinbench.simulators import telomere_recovery as model
from studies.telomere.recovery import calibration, evaluate, noise, overhang


def brute(x, y, train, i, q):
    x = x.copy()
    center = np.nanmedian(x[train], axis=0)
    x = np.where(np.isnan(x), center, x)
    x = (x - x[train].mean(0)) / x[train].std(0)
    if q:
        x = np.column_stack([x, x[:, 0] ** 2, x[:, 1] ** 2, x[:, 0] * x[:, 1]])
    x = (x - x[train].mean(0)) / x[train].std(0)
    b = x[train]
    avg = y[train].mean()
    return np.array(
        [
            avg
            + x[i]
            @ np.linalg.solve(
                b.T @ b + len(b) * k * np.eye(b.shape[1]), b.T @ (y[train] - avg)
            )
            for k in (0.001, 0.01, 0.1, 1, 10, 100, 1000)
        ]
    )


class TestRecovery(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(610)
        self.x = rng.normal(size=(12, 2))
        self.y = 1 + self.x[:, 1] + 0.4 * rng.normal(size=12)
        self.x[3, 0] = np.nan
        self.side = np.arange(12) % 2 == 0

    def test_units(self):
        v = model.deficit([0.4], [0.5])
        np.testing.assert_allclose(v, [[1.5, 1]])
        np.testing.assert_allclose(model.deficit([0.4], [0.5], True), [[0.6, 0.4]])
        for x in [0, -0.1, 1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                model.deficit([x], [0.5])

    def test_nested_refit_against_normal_equations(self):
        ids = np.arange(len(self.y))
        for q in (True, False):
            p, s, _ = model.crossfit(self.x, self.y, q, self.side, inner_scale=True)
            for i in ids:
                train = ids[ids != i]
                mse = np.mean(
                    [
                        (brute(self.x, self.y, train[train != j], j, q) - self.y[j])
                        ** 2
                        for j in train
                    ],
                    axis=0,
                )
                self.assertAlmostEqual(s[i], np.sqrt(mse.min()))
                self.assertAlmostEqual(
                    p[i], brute(self.x, self.y, train, i, q)[mse.argmin()]
                )

    def test_no_test_outcome_in_scales_or_predictions(self):
        for opposite in (True, False):
            mask = self.side if opposite else np.arange(len(self.x)) == 2
            altered = self.y + mask * 1e6
            for cv in (False, True):
                orig = model.crossfit(self.x, self.y, True, self.side, opposite, cv)
                new = model.crossfit(self.x, altered, True, self.side, opposite, cv)
                for a, b in zip(orig[:2], new[:2], strict=True):
                    np.testing.assert_allclose(a[mask], b[mask])

    def test_exchange_keeps_both_inputs_together(self):
        x = np.column_stack([self.x, self.y**2])
        _, error = model.predict(x, self.y, False, self.side, exchange=True)
        for j in [2, 3]:
            peers = [
                i for i in range(len(x)) if i != j and self.side[i] == self.side[j]
            ]
            losses = []
            for i in peers:
                test = x.copy()
                test[j, -2:] = x[i, -2:]
                losses.append(
                    (model.predict(test, self.y, False, self.side)[0][j] - self.y[j])
                    ** 2
                )
            self.assertAlmostEqual(error[j], np.mean(losses))

    def test_bounds(self):
        z = np.random.default_rng(81).normal(size=(40, 3))
        for x in (z, z[:, [0, 0, 0]]):
            w = np.array([0.3, 0.7, -1])
            err = model.residual_bounds(w, x.mean(0), x.std(0, ddof=1), len(x))
            rmse = np.mean((x @ w) ** 2) ** 0.5
            self.assertAlmostEqual(err["bias"], (x @ w).mean())
            self.assertLessEqual(err["rmse"][0], rmse + 1e-12)
            self.assertGreaterEqual(err["rmse"][1], rmse - 1e-12)

    def test_external_identities(self):
        record = json.loads((evaluate.HERE / "calibration.json").read_text())
        a = record["minimax_fraction"]
        b = []
        for data in calibration.SITES.values():
            v = calibration.site(data, {"a": [a, -a]})
            b.append(v["models"]["a"]["bias"])
            for t in v["sensitivity"]:
                eps = calibration.site(data, {"t": [t, -t]})["models"]["t"]
                self.assertAlmostEqual(
                    abs(eps["bias"]) * v["n"] ** 0.5 / eps["sd"][1], 2.241402728, 6
                )
        self.assertAlmostEqual(sum(b), 0, 3)
        self.assertAlmostEqual(b[0], record["bias_floor_cc"], 3)

    def test_gates_and_scale_audit(self):
        def read(stem):
            return json.loads((evaluate.HERE / (stem + ".json")).read_text())

        study, assay, sensitivity = map(read, ["results", "overhang", "stability"])
        self.assertFalse(study["passed"])
        self.assertAlmostEqual(study["right_source_check"]["r2"], 0.183, 3)
        self.assertAlmostEqual(overhang.partial(), assay["coefficient"], 6)
        self.assertTrue(assay["blood"]["signal"])
        self.assertFalse(assay["liver"]["signal"])
        self.assertLess(noise.shared_noise()["max_share_if_5pct"], 1)
        for tissue in ["blood", "liver"]:
            self.assertFalse(assay[tissue]["superiority"])
            for mode in ["person", "procedure"]:
                for family in ["linear", "quadratic"]:
                    self.assertEqual(
                        sensitivity[tissue][mode]["rmse"][family + "_old"],
                        assay[tissue][family][mode]["rmse"]["fixed"],
                    )
