"""Independent synthetic checks for the linked telomere benchmark."""

import json
import unittest

import numpy as np

from biotwinbench.simulators.telomere_graft import alternatives, displaced, predict
from studies.telomere.graft import ages, bounds, early, sources


class Graft(unittest.TestCase):
    def test_sample_loss_identity(self):
        z = np.array([0.18, 0.53, 0.76, 0.21, 0.46, 0.78])
        for a in [0, 0.60, z.mean()]:
            direct = np.sqrt(np.mean((z - a) ** 2))
            self.assertAlmostEqual(
                direct, early.error(len(z), z.mean(), z.std(ddof=1), a)
            )

    def test_worst_possible_overlap(self):
        d = np.array([0.34] * 8 + [1.0] * 2)
        r = early.overlap(10, 2, d.mean(), d.std(), 0.6)
        self.assertAlmostEqual(r["remaining_mean_floor"], 0.34)
        self.assertAlmostEqual(r["mse_saving_floor"], 0.34**2 - (0.34 - 0.6) ** 2)
        self.assertGreater(
            early.study()["removal"]["allow_rounding"]["mse_saving_floor"], 0
        )
        self.assertLess(early.study()["removal"]["one_more"]["mse_saving_floor"], 0)

    def test_oracle_regression_identity(self):
        x = np.arange(8.0)
        y = 6 - 0.3 * x + np.sin(x)
        expected = np.sqrt(np.mean((np.polyval(np.polyfit(x, y, 1), x) - y) ** 2))
        study = {"n": len(y), "display_bounds": [0.3, 0.4], "rmse": 0.35}
        result = early.regression(study, y.std(ddof=1), abs(np.corrcoef(x, y)[0, 1]))
        self.assertAlmostEqual(result["rmse"], expected)

    def test_monotone_bound(self):
        # Two known reversals, no overlap. Adjacent pairs pool to identical fits.
        a = np.array([[0, 5], [10, 25], [20, 40], [30, 52]])
        total, worst = bounds.lower_bound(a, 0, pixels=1)
        self.assertEqual(total, 0)
        a[[0, 1, 2, 3], 1] = [25, 5, 52, 40]
        total, worst = bounds.lower_bound(a, 0, pixels=1)
        self.assertAlmostEqual(total, 20**2 / 2 + 12**2 / 2)
        self.assertAlmostEqual(worst, 12**2 / 2)
        with self.assertRaises(ValueError):
            bounds.lower_bound(a, 13)

    def test_oracle_never_below_floor(self):
        rng = np.random.default_rng(330)
        for _ in range(20):
            pts = np.column_stack([np.arange(16) * 10, rng.integers(0, 50, 16)])
            bound, delete = bounds.lower_bound(pts, 3, 1)
            y = pts[:, 1] + rng.uniform(-3, 3, 16)
            # Isotonic least squares with explicit pooling in downward pixel units.
            for k in range(-1, len(y)):
                z = y if k == -1 else np.delete(y, k)
                blocks = []
                for v in z:
                    blocks.append([v])
                    while len(blocks) > 1 and np.mean(blocks[-2]) > np.mean(blocks[-1]):
                        last = blocks.pop()
                        blocks[-1].extend(last)
                best = sum(np.sum((b - np.mean(b)) ** 2) for b in blocks)
                self.assertLessEqual((bound if k == -1 else delete), best + 1e-7)

    def test_two_age_enclosure(self):
        rng = np.random.default_rng(421)
        for p in range(15):
            x = rng.uniform(3, 74, 75)
            y = rng.uniform(3, 74, 75)
            for s, r in [(slice(45), 0.06), (slice(45, None), 0.83)]:
                v = x[s] - x[s].mean()
                noise = y[s] - y[s].mean()
                noise -= v * (noise @ v) / (v @ v)
                y[s] = 40 + 7 * (
                    r * v / v.std() + np.sqrt(1 - r * r) * noise / noise.std()
                )
            groups = [
                y[:31] + rng.uniform(-3, 3, 31),
                y[45:67] + rng.uniform(-3, 3, 22),
            ]
            low, high = ages.age_bounds(groups, 3)
            t = np.corrcoef(x, y)[0, 1]
            self.assertLessEqual(low, t)
            self.assertLessEqual(t, high)
            target = 0.3 * x + 0.9 * y + rng.normal(size=75)
            a, b = np.corrcoef([target, x, y])[0, 1:]
            r2 = 1 - np.var(
                target
                - np.column_stack([x, y, np.ones(75)])
                @ np.linalg.lstsq(
                    np.column_stack([x, y, np.ones(75)]), target, rcond=None
                )[0]
            ) / np.var(target)
            self.assertLessEqual(
                r2, ages.worst_r2([low, high], round(a, 2), round(b, 2)) + 1e-8
            )

    def test_no_test_label_in_fit(self):
        rng = np.random.default_rng(544)
        panel = [rng.normal(size=(14, k)) for k in (7, 5, 5, 5, 5)]
        split = np.arange(14) % 2 == 1
        e, _ = predict(*panel, split)
        other = panel[2] + split[:, None] * 500
        f, _ = predict(*panel[:2], other, *panel[3:], split)
        for k in e:
            np.testing.assert_allclose(
                e[k][split] + panel[2][split], f[k][split] + other[split], atol=1e-9
            )

    def test_swap(self):
        d = np.arange(6.0)[:, None]
        y = displaced(d)
        idx = np.arange(6)
        errors = alternatives(d, idx, y, [idx[idx != i] for i in idx])
        self.assertEqual(errors[0, 0], 11)
        with self.assertRaises(ValueError):
            alternatives(d, idx, y, [idx] * 6)

    def test_parse(self):
        meta = " ".join(f"{i} 10 20 30 F AA No BM 40 50 M" for i in range(1, 31))
        channels = " ".join(["6.5 7.5 N"] * 5)
        rows = " ".join(
            f"{i} 30 {channels} {i}D 50 {channels} {i} D age {channels}"
            for i in range(1, 31)
        )
        panel, repeat, flags = sources.parse(meta, rows)
        self.assertTrue(np.all(panel[0][0] == [50, 30, 10, 1, 0, 40, 20]))
        self.assertTrue(np.all(repeat == 6.5))
        self.assertEqual(flags[:, :3].sum(), 0)
        with self.assertRaises(ValueError):
            sources.parse(meta, rows.replace("1D 50", "2D 50", 1))

    def test_archive_conclusions(self):
        from studies.telomere.graft.evaluate import HERE

        d = json.loads((HERE / "results.json").read_text())
        self.assertEqual(d["discrepancies"], [2, 1, 0, 1])
        self.assertEqual(d["reduced"]["n"], 26)
        self.assertFalse(any(d[k] for k in ("donor_signal", "specific", "superior")))
        self.assertLess(
            d["full"]["lymphocytes"]["rmse"]["regression"],
            d["full"]["lymphocytes"]["rmse"]["displacement"],
        )


class Adjusted(unittest.TestCase):
    def test_per_row_overlap_cap(self):
        from studies.telomere.graft.contraction import deletion_cap

        x, z, c = np.random.default_rng(9512).normal(size=(3, 1000))
        for w in (0.1, 1, 3.5, 4):
            q = z - 0.17425 * x
            p = z - c
            cap = deletion_cap(x, z, c, w=w)
            self.assertTrue((cap >= np.maximum(p**2 - q**2, 0) - 1e-12).all())
            np.testing.assert_allclose(
                cap - (p**2 - q**2),
                ((w - 1) * p - (w + 1) * q) ** 2 / (4 * w),
                atol=1e-12,
            )
        with self.assertRaises(ValueError):
            deletion_cap(0, 1, 0, w=0)

    def test_empirical_error_from_moments(self):
        from biotwinbench.simulators.telomere_graft import adjusted
        from studies.telomere.graft.contraction import projected

        rng = np.random.default_rng(514)
        donor = rng.normal(7.36, 0.8, 370)
        post = 0.8 * donor + 1 + rng.normal(0, 0.32, 370)
        gap = donor - post
        scores = projected(
            np.corrcoef(donor, post)[0, 1],
            post.std(ddof=1),
            gap.std(ddof=1),
            post.mean(),
            gap.mean(),
        )
        self.assertAlmostEqual(scores["donor_sd"], donor.std(ddof=1))
        self.assertAlmostEqual(scores["best_constant"], gap.std())
        self.assertAlmostEqual(
            scores["adjusted"], np.sqrt(np.mean((post - adjusted(donor)) ** 2))
        )
        self.assertAlmostEqual(
            scores["best_line"],
            (post - np.polyval(np.polyfit(donor, post, 1), donor)).std(),
        )

    def test_hard_case(self):
        from studies.telomere.graft.contraction import lower_bound, projected

        bound = lower_bound()
        self.assertGreater(bound["min_sse_saving"], 0.045)
        self.assertLess(bound["min_percent"], 0.1)
        self.assertLess(projected()["best_line"], projected()["adjusted"])
        self.assertLess(projected()["adjusted"], projected()["best_constant"])
