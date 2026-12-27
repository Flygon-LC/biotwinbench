"""Synthetic, no-network checks for the time-ordered comparisons."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ("numpy", "openpyxl", "pypdf", "PIL", "scipy")):
    raise unittest.SkipTest("optional telomere analysis packages")

import numpy as np

from biotwinbench.simulators import telomere_clocklink as model
from studies.telomere.clocklink import sources, view
from studies.telomere.reserve import (
    bound,
    center,
    clones,
    pair,
    portability,
    specificity,
    timing,
)


class Clock(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(550)
        a = self.rng.normal
        self.data = model.Panel(
            np.repeat(np.arange(12), 2),
            a(size=(24, 4)),
            a(size=(24, 3)),
            a(size=(24, 3)),
            a(size=(24, 2)),
        )
        self.train = self.data.group < 9

    def test_future_hidden_including_rank(self):
        v = self.data.future.copy()
        v[~self.train] += 350
        for rank in (True, False):
            for k in model.BLOCKS:
                link = model.import_link(self.data, k, rank)

                def forecast(d, k=k, link=link, rank=rank):
                    return model.fold_predictions(d, k, link, self.train, 7, rank)

                original = forecast(self.data)
                changed = forecast(self.data._replace(future=v))
                for key, p in original.items():
                    np.testing.assert_array_equal(p, changed[key])

    def test_no_cross_family_match(self):
        index = model.nearest(self.data.base, self.data.group)
        self.assertTrue((self.data.group[index] != self.data.group).all())
        self.train[-1] = True
        with self.assertRaisesRegex(ValueError, "overlap"):
            model.fold_predictions(self.data, "length", np.zeros((2, 1)), self.train, 1)

    def test_zero_link_restores_refit(self):
        p = model.fold_predictions(
            self.data, "clocks", np.zeros((1, 2)), self.train, 17
        )
        np.testing.assert_allclose(p["linked"], p["reduced"])
        np.testing.assert_allclose(p["matched"], p["reduced"])

    def test_curve_includes_crossing(self):
        self.assertAlmostEqual(model.ceiling([2, 3], [1, 0.1])["weight"], 1 / 2.9)
        for a, b in [(1, 4), (4, 1), (-1, 2)]:
            left, right = [a, b], [0.7, 1]
            t = np.linspace(0, 1, 10001)
            bound_value = model.ceiling(left, right)["gain"]
            self.assertAlmostEqual(
                bound_value,
                np.max(np.minimum(a * t - b * t * t, 0.7 * t - t * t)),
                places=4,
            )

    def test_wave_order(self):
        header = [None] * 44
        r = [None] * 44
        r[1] = 25
        for i, k in [(11, "PhenoAge"), (14, "GrimAge2"), (41, "aTL")]:
            header[i : i + 3] = [k + "_" + w for w in ("T0", "T36", "T6")]
            r[i : i + 3] = [30, 32, 31]
        d = sources.mothers([header, r])
        self.assertAlmostEqual(d.future[0, 1], 6)
        self.assertAlmostEqual(sources.mothers([header, r], last=True).future[0, 1], 7)

    def test_demo(self):
        view.check()


class Donors(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(821)
        self.x = rng.normal(size=(6, 2, 5))
        self.v = self.x[:, 0] - self.x[:, 1]
        self.y = rng.normal(size=6)
        self.s = np.ones(6)
        self.sign = np.array([1, -1, 1, -1, -1, 1])

    def test_reorient_preserves_prediction(self):
        y = self.y * self.sign
        x = self.x.copy()
        x[self.sign < 0] = x[self.sign < 0, ::-1, :]
        outputs = clones.models(self.v, self.y, self.s)
        reoriented = clones.models(self.v * self.sign[:, None], y, self.sign)
        for k, v in outputs.items():
            np.testing.assert_allclose(v, reoriented[k] * self.sign, atol=1e-9)
        a = center.validate(self.x, self.y, self.s, np.arange(6))
        b = center.validate(x, y, self.sign, np.arange(6))
        np.testing.assert_allclose(a, b * self.sign[:, None], atol=1e-9)

    def test_status_and_marker_exclude_target(self):
        y = self.y.copy()
        y[2] += 50
        for k, p in clones.models(self.v, self.y, self.s).items():
            self.assertAlmostEqual(p[2], clones.models(self.v, y, self.s)[k][2])
        a = center.validate(self.x, self.y, self.s, np.arange(6))
        b = center.validate(self.x, y, self.s, np.arange(6))
        np.testing.assert_allclose(a[2], b[2])

    def test_absolute_holdout(self):
        group = np.repeat(np.arange(3), 2)
        held = group == 1
        y = self.y.copy()
        y[held] += 800
        np.testing.assert_allclose(
            specificity.forecast(self.v, self.y, group, held),
            specificity.forecast(self.v, y, group, held),
        )

    def test_pair_excludes_both_outcomes(self):
        y = self.y.copy()
        y[:2] += 100
        ix = np.triu_indices(6, 1)
        for solve in [
            lambda Y: portability.pair_fit(self.v, Y, ix),
            lambda Y: pair.crossfit(self.v, Y, self.s, ix),
        ]:
            self.assertEqual(solve(y)[0], solve(self.y)[0])

    def test_tied_and_incomparable(self):
        x = np.array([[0, 1], [0, 1], [1, 0], [2, 2]])
        np.testing.assert_allclose(
            bound.increasing(x, np.array([2, 4, 1, 8.0])), [3, 3, 1, 8]
        )
        np.testing.assert_allclose(
            bound.increasing(np.arange(3)[:, None], np.array([4, 3, 2.0])), [3, 3, 3]
        )

    def test_fast_extension_matches_all_cuts(self):
        x = np.random.default_rng(14).integers(0, 4, (40, 6))
        train = np.arange(6) >= 2
        held = [0, 1]
        a = timing.batch_extend(x, train, held, self.y[train])
        b = [pair.extend(m[train, None], self.y[train], m[held, None]) for m in x]
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_curve_compromise(self):
        w, f = bound.compromise(10, 0.4)
        for k in [10, 0.4]:
            self.assertAlmostEqual(f, 1 - (1 - w / k) ** 2)
        self.assertEqual(bound.compromise(10, -1), (0, 0))

    def test_dental_margin(self):
        from itertools import product

        ix = np.triu_indices(6, 1)
        t = portability.difference(self.y, ix)
        u = portability.difference(self.v[:, 0], ix)
        c = portability.difference(self.v[:, 1], ix)

        def gap(e):
            v = t + portability.difference(np.array(e), ix)
            return np.mean((v - u) ** 2 - (v - c) ** 2)

        self.assertAlmostEqual(
            portability.worst_gap(t, u, c, ix, 1),
            min(map(gap, product([-1, 1], repeat=6))),
        )
