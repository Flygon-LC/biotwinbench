"""Tiny synthetic panels and published aggregates, without downloading files."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from biotwinbench.simulators import telomere_readout as sim
from studies.telomere.readout import assay, families, sources, view


class Transport(unittest.TestCase):
    def setUp(self):
        self.data = [
            sim.Study(
                str(i),
                str(i % 3),
                i % 2 == 0,
                4 + i * 0.2,
                35 + i,
                i % 3 == 0,
                55 + i,
                10,
                10.0 + i,
                9.5 + i,
                1.0 + i / 50,
                1.1 + i / 60,
                (-0.1 if i == 3 else 0.92 - i / 10),
            )
            for i in range(8)
        ]

    def test_pool(self):
        a = np.array([3.0, 4.0, 7.0])
        b = np.array([1.0])
        m, s = sim.combine([(3, a.mean(), a.std(ddof=1)), (1, 1.0, 0.0)])
        v = np.r_[a, b]
        np.testing.assert_allclose([m, s], [v.mean(), v.std(ddof=1)])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sim.combine([(1, 0.0, 1.0)])
        with self.assertRaises(ValueError):
            replace(self.data[0], correlation=1.1)
        with self.assertRaises(ValueError):
            sim.transport(self.data[:3])
        with self.assertRaises(ValueError):
            sim.family_weight(0.2, 0.8, 0.9)
        with self.assertRaises(ValueError):
            sim.family_weight(0.3, 0.0, 0.5)

    def test_summary_vs_people(self):
        a = np.array([4.0, 8.0, 12.0, 5.0, 7.0])
        b = np.array([3.0, 11.0, 6.0, 4.0, 10.0])
        s = sim.Study(
            "a",
            "A",
            False,
            2.0,
            40.0,
            True,
            len(a),
            1,
            a.mean(),
            b.mean(),
            a.std(ddof=1),
            b.std(ddof=1),
            np.corrcoef(a, b)[0, 1],
        )
        for k in (-0.1, 0.0, s.slope, 1.0):
            for u in (0.0, s.drift):
                pred = a.mean() + k * (a - a.mean()) + u * a.std(ddof=1)
                self.assertAlmostEqual(s.loss(k, u), np.mean((pred - b) ** 2) / a.var())

    def test_hide_outcome(self):
        fits, _ = sim.transport(self.data)
        changed = list(self.data)
        changed[2] = replace(changed[2], sd1=33.0, later=8.0, correlation=-1.0)
        new, _ = sim.transport(changed)
        for k in fits:
            self.assertAlmostEqual(fits[k][2], new[k][2])
        other = changed.copy()
        other[5] = replace(changed[5], sd1=18.0, later=11.0, correlation=0.01)
        base = sim.transport(self.data, country=True)[0]
        new = sim.transport(other, country=True)[0]
        for k in base:
            self.assertAlmostEqual(base[k][2], new[k][2])

    def test_study_refit(self):
        weights = np.array([1, 2, 2, 1, 0, 1, 3, 2])
        fits, _ = sim.transport(self.data, weights)
        for i in range(len(weights)):
            ids = np.repeat(np.arange(len(weights)), weights)
            ids = ids[ids != i]
            x = np.array(
                [
                    [
                        s.age,
                        s.years,
                        np.log(s.n),
                        s.blind,
                        np.log(s.sd0 / s.first),
                        s.trf,
                    ]
                    for s in self.data
                ]
            )
            y = np.array([s.slope for s in self.data])[ids]
            z = (x - x[ids].mean(0)) / x[ids].std(0)
            coef = np.linalg.lstsq(
                np.vstack([z[ids], np.eye(6)]),
                np.r_[y - y.mean(), np.zeros(6)],
                rcond=None,
            )[0]
            self.assertAlmostEqual(
                fits["assay"][i], float(np.clip(y.mean() + z[i] @ coef, 0, 1))
            )

    def test_labels(self):
        flag = np.array([s.trf for s in self.data])
        fits, _ = sim.transport(self.data, labels=np.array([flag, ~flag]))
        np.testing.assert_allclose(fits["assay"][0], fits["assay"][1])
        np.testing.assert_allclose(
            fits["history"], sim.transport(self.data)[0]["history"]
        )

    def test_concordance(self):
        x = np.random.default_rng(33).uniform(1, 2, (20, 2, 2))
        x[:, 0, 1] = x[:, 0, 0] * 2
        g = assay.calibration(self.data, x)
        self.assertAlmostEqual(g["floor"], 1.0)
        np.testing.assert_allclose(g["loss"]["floor"], g["loss"]["copy"])


class Forecast(unittest.TestCase):
    def test_constraint(self):
        self.assertAlmostEqual(sim.family_weight(0.4, 0.4, 0.6), 0.5)
        self.assertAlmostEqual(sim.family_weight(0.4, 0.0, 0.0), 1.0)

    def test_select(self):
        a = np.array(
            [[45, 0, 1, 1.0], [50, 0, 2, 2.0], [51, 0, 3, 4.0], [55, 0, 4, 3.0]]
        )
        b = np.array([[45.2, 0, 1, 1.5], [50.1, 0, 2, 1.9]])
        obs = families.select([a, b])
        self.assertEqual(len(obs), 1)
        np.testing.assert_allclose(np.exp(obs[0][1]), [1, 2, 1.5, 1.9])
        self.assertEqual(obs[0][-1], 55)
        b[1, 2] = 3
        self.assertEqual(families.select([a[:2], b], True), [])

    def test_whole_family_and_copies(self):
        rng = np.random.default_rng(19)
        f = np.repeat(np.arange(6), [2, 2, 1, 2, 1, 1])
        y = rng.normal(size=len(f))
        x = rng.normal(size=(len(f), 3))
        x[:, 0] = 2.0
        w = 1 / np.bincount(f)[f]
        d = families.Series(f, x, x, y, y, w)
        reps = np.array([3, 0, 4, 2, 1, 1])
        actual = families.estimate(d, x, reps)
        for i, g in enumerate(f):
            u = (g != f) * reps[f] * w
            center = np.average(x, axis=0, weights=u)
            sd = np.average((x - center) ** 2, axis=0, weights=u) ** 0.5
            sd[0] = 1.0
            z = (x - center) / sd
            mid = np.average(y, weights=u)
            coef = np.linalg.lstsq(
                np.vstack([z * u[:, None] ** 0.5, np.eye(3)]),
                np.r_[(y - mid) * u**0.5, np.zeros(3)],
                rcond=None,
            )[0]
            self.assertAlmostEqual(actual[i], mid + z[i] @ coef)
        alt = y.copy()
        alt[f == 0] += 55.0
        np.testing.assert_allclose(
            actual[:2], families.estimate(replace(d, target=alt), x, reps)[:2]
        )

    def test_ceiling(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = -a
        for target, t in [(a * 0.4, 0.3), (2 * a, 0.0), (-2 * a, 1.0)]:
            q = sim.mixture_bounds(target, a, b, np.ones(4))
            self.assertAlmostEqual(q["weight"], t)
            self.assertAlmostEqual(
                np.polyval(q["quadratic"], t),
                np.mean((target - ((1 - t) * a + t * b)) ** 2),
            )
        self.assertEqual(sim.mixture_bounds(b, a, a, np.ones(4))["max_gain"], 0.0)

    def test_unsafe_cache(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "empty"
            src.touch()
            for name in sources.FILES:
                (Path(tmp) / name).symlink_to(src)
            with self.assertRaisesRegex(ValueError, "symlink"):
                sources.verify(Path(tmp))

    def test_archived_results(self):
        report = json.loads((view.HERE / "results.json").read_text())
        self.assertEqual(report["twins"]["matched"]["distinct_assignments"], 1)
        self.assertEqual(report["twins"]["other_matches"]["distinct_assignments"], 500)
        self.assertFalse(report["twins"]["passed"])
        self.assertFalse(report["cohorts"]["passed"])
        self.assertAlmostEqual(report["cohorts"]["reduction"], 1.50793362)
        view.check()


class Mixture(unittest.TestCase):
    def test_against_two_stage_loop(self):
        from studies.telomere.readout import mixture

        rng = np.random.default_rng(77)
        logs = rng.normal(size=(12, 3))
        x = rng.normal(size=(12, 5))
        cells = rng.dirichlet(np.ones(7), size=(12, 2))
        count = np.array([2, 1, 1, 4, 0, 1, 1, 1, 1, 1, 1, 2])
        got = mixture.fits(logs, x, cells, count, 10)
        for i in range(len(logs)):
            ids = np.repeat(np.arange(12), count)
            ids = ids[ids != i]

            def direct(z, y, ids=ids):
                center = z[ids].mean(0)
                zz = (z - center) / z[ids].std(0)
                ym = y[ids].mean()
                p = zz.shape[1]
                coeff = np.linalg.lstsq(
                    np.vstack([zz[ids], np.sqrt(10) * np.eye(p)]),
                    np.r_[y[ids] - ym, np.zeros(p)],
                    rcond=None,
                )[0]
                return ym + zz @ coeff

            fitted = direct(cells[:, 1] - cells[:, 0], logs[:, 1] - logs[:, 0])
            adjusted = logs[:, :2] + fitted[:, None] * [0.5, -0.5]
            expected = direct(np.column_stack([x, adjusted]), logs[:, 2])[i]
            self.assertAlmostEqual(got["adjusted"][i], expected)
            np.testing.assert_allclose(logs[:, :2].mean(1), adjusted.mean(1))

    def test_no_target_leak(self):
        from studies.telomere.readout import mixture

        rng = np.random.default_rng(8)
        log = rng.normal(size=(10, 3))
        args = (
            rng.normal(size=(10, 5)),
            rng.dirichlet(np.ones(7), size=(10, 2)),
            np.ones(10),
            1,
        )
        fit = mixture.fits(log, *args)
        log[3, 2] += 1000
        new = mixture.fits(log, *args)
        for k in fit:
            self.assertAlmostEqual(new[k][3], fit[k][3])
