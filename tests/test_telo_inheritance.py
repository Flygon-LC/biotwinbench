"""Small exact checks for transfer and leakage, with no participant files."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_inheritance import EndModel
from studies.telomere.inheritance import evaluate, refit, sources, specificity, transfer


class Inheritance(unittest.TestCase):
    def test_fixed_effect(self):
        rows = [
            ("a", "father", 1, 4),
            ("a", "father", 3, 5),
            ("a", "mother", 201, 15),
            ("a", "mother", 203, 16),
        ]
        model = EndModel.fit(rows)
        self.assertAlmostEqual(model.slope, 0.5)
        self.assertAlmostEqual(model.step("a", "mother", 202), 15.5)
        self.assertAlmostEqual(model.step("a", "father", 2), 4.5)
        with self.assertRaises(ValueError):
            model.step("a", "father", np.nan)
        with self.assertRaises(ValueError):
            EndModel.fit(rows[::2])

    def test_source_guard(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "trio-source.zip").write_text("foo")
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                sources.load(d)
            Path(d, "arm-source.zip").write_text("foo")
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                transfer.family_tables(d)

    def test_lineage(self):
        rows = [
            (),
            (),
            (None, "chrEnd.hap", "gen1", "gen2", "gen3"),
            (None, "GM-PAN010.chr06.q.hap2", "NA", 1.0, 3.0),
            (None, "GF-PAN011.chrX.p.hap1", 3.0, 2.0, 1.0),
        ]
        (t,) = sources.lineage(rows)
        self.assertEqual(t.arm, "chr6q")
        self.assertIsNone(t.first)
        self.assertEqual(t.origin, "mother")
        with self.assertRaises(ValueError):
            sources.lineage(rows + [rows[3]])

    def test_hidden_chromosome_has_no_effect(self):
        rng = np.random.default_rng(351)
        chrom = np.repeat(np.arange(7), 2)
        test = chrom == 4
        y = rng.normal(size=14)
        wrong = y.copy()
        wrong[test] += 1000
        x = rng.normal(size=(14, 5))
        x[:, 4] = 1.0
        d = rng.normal(size=14)
        for quadratic in (False, True):
            a, b = (
                refit.refits(x, t, chrom, d, 0.2 * d, quadratic) for t in (y, wrong)
            )
            np.testing.assert_allclose(a[:, test], b[:, test], atol=1e-12)
        np.testing.assert_allclose(
            evaluate.offset(d, y, chrom)[test], evaluate.offset(d, wrong, chrom)[test]
        )

    def test_nested_against_augmented_least_squares(self):
        rng = np.random.default_rng(134)
        groups = np.repeat(np.arange(7), 2)
        x = rng.normal(size=(14, 3))
        y = rng.normal(size=(14, 2))
        outer = groups == 6
        for quadratic in (False, True):

            def brute(train, test, penalty, quad=quadratic):
                def standard(z):
                    return (z - z[train].mean(0)) / z[train].std(0)

                z = standard(x)
                if quad:
                    z = standard(
                        np.column_stack(
                            [z]
                            + [
                                z[:, a] * z[:, b]
                                for a, b in itertools.combinations_with_replacement(
                                    range(z.shape[1]), 2
                                )
                            ]
                        )
                    )
                X = np.vstack(
                    [z[train], np.eye(z.shape[1]) * np.sqrt(train.sum() * penalty)]
                )
                mu = y[train].mean(0)
                Y = np.vstack([y[train] - mu, np.zeros((z.shape[1], 2))])
                return z[test] @ np.linalg.lstsq(X, Y, rcond=None)[0] + mu

            err = []
            for lam in refit.PENALTIES:
                err.append(
                    sum(
                        (
                            (
                                brute(~outer & (groups != g), groups == g, lam)
                                - y[groups == g]
                            )
                            ** 2
                        ).sum(0)
                        for g in range(6)
                    )
                )
            best = refit.PENALTIES[np.argmin(err, axis=0)]
            expected = np.column_stack(
                [brute(~outer, outer, p)[:, i] for i, p in enumerate(best)]
            )
            np.testing.assert_allclose(
                expected, refit.outer(x, y, groups, outer, quadratic), atol=1e-10
            )

    def test_exact_swaps(self):
        rng = np.random.default_rng(90)
        y, base, step = rng.normal(size=(3, 10))
        report = evaluate.contrast(
            y, base, step, np.repeat(np.arange(5), 2), np.tile([0, 1], 5)
        )
        costs = []
        for flags in itertools.product((False, True), repeat=5):
            alt = step.copy().reshape(-1, 2)
            alt[list(flags)] = alt[list(flags), ::-1]
            costs.append(np.mean(np.diff((y - base).reshape(-1, 2) - alt, axis=1) ** 2))
        self.assertAlmostEqual(
            report["exact_swap_p"], np.mean(np.array(costs) <= costs[0])
        )
        self.assertAlmostEqual(report["rmse"]["linked"], np.sqrt(costs[0]))

    def test_shared_offsets_cancel(self):
        rng = np.random.default_rng(8)
        p, c = rng.normal(size=(2, 16))
        ch = np.repeat(np.arange(8), 2)
        r = specificity.pairing(p, c, ch, 0.2)
        s = specificity.pairing(p + 100, c - 50, ch, 0.2)
        self.assertAlmostEqual(r["r"], s["r"])
        self.assertAlmostEqual(r["rmse"]["linked"], s["rmse"]["linked"])

    def test_variant_subtraction(self):
        groups = {
            (1, "a"): [
                (None, 20, 200.0, 1.0),
                (None, 33, 300.0, 280.0),
                (None, 28, 45.0, 25.0),
            ]
        }
        ((_, _, _, v),) = transfer.prepare(groups, 20, 1)
        np.testing.assert_allclose(v, [0.0, 0.0])
        with self.assertRaises(ValueError):
            transfer.prepare(groups, 40, 1)

    def test_archive_claims(self):
        main = json.loads((evaluate.HERE / "results.json").read_text())
        other = json.loads((evaluate.HERE / "transfer.json").read_text())
        self.assertEqual(main["decision"], evaluate.gates(main))
        self.assertTrue(main["decision"]["signal"])
        self.assertFalse(main["decision"]["superiority"])
        self.assertFalse(other["decision"]["transfer"])
        self.assertTrue(other["decision"]["variant"])
        self.assertEqual(other["deeper"]["positive_families"], 5)
        self.assertLess(
            main["two_step"]["tests"]["linked_vs_observed_mother"]["gain"], 0
        )
