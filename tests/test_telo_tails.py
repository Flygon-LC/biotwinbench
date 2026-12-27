import json
import unittest
from dataclasses import replace

import numpy as np

from biotwinbench.simulators import telomere_tails as m
from studies.telomere.tails import audit, replay, view
from studies.telomere.tails import evaluate as ev


def fake():
    rng = np.random.default_rng(808)

    def readings():
        return {
            (c, s, h): rng.uniform(1000, 7000, size=(5 + h, 7))
            for c in range(1, 5)
            for s in (b"-", b"+")
            for h in (1, 2)
        }

    return [(readings(), readings(), 0) for _ in range(6)]


class Tails(unittest.TestCase):
    def test_lock(self):
        ev.check_plan()

    def test_cut(self):
        self.assertAlmostEqual(m.contrast([[2] * 19, [3]]), 0.5)
        self.assertAlmostEqual(m.contrast([[2], [2, 2, 2]]), 0)
        self.assertAlmostEqual(m.contrast([[1], [2], [2], [2, 2, 2]], 0.5), 1 / 3)
        self.assertAlmostEqual(m.contrast([[1], [2], [2], [2, 2, 2]], 0.1), 0.2)

    def test_bad_data(self):
        for bad in ([[1]], [[np.nan], [1]], [[1], []]):
            with self.assertRaises(ValueError):
                m.contrast(bad)
        with self.assertRaises(ValueError):
            m.simulate([1, 1], 0)
        with self.assertRaises(ValueError):
            m.make(fake(), True, 20)

    def test_invariants(self):
        for a in (0.15, 0.25, 0.35):
            self.assertAlmostEqual(m.simulate([2, 2, 3, 3], a), m.simulate([2, 3], a))
            self.assertAlmostEqual(m.simulate([2, 3], a), -m.simulate([13, 12], a))
            self.assertAlmostEqual(m.simulate([1, 4, 4, 1], a), 0)
            self.assertTrue(0 < m.simulate([2, 3], a) < 2 * a)

    def test_groups(self):
        np.testing.assert_allclose(m.weights([3, 2, 3, 3]), [1 / 6, 0.5, 1 / 6, 1 / 6])
        t = fake()
        del t[0][0][1, b"-", 1]
        self.assertEqual(len(m.make(t, True).sample), 23)
        self.assertEqual(len(m.make(t, False).sample), 47)

    def test_swap(self):
        a, b, _ = fake()[0]
        x, y = a[1, b"-", 1], b[1, b"-", 1]
        np.testing.assert_allclose(
            m.features([x, y], 0.25), -m.features([y, x], 0.25), atol=1e-13
        )
        np.testing.assert_allclose(m.features([x, y, y, x], 0.25), 0, atol=1e-13)

    def test_outcomes_excluded(self):
        d = fake()
        for sides in [True, False]:
            t = m.make(d, sides)
            for _, b, _ in d:
                for r in b.values():
                    r[:, 0] = np.arange(len(r)) + 1
            p = m.make(d, sides)
            np.testing.assert_array_equal(p.x, t.x)
            fits = {k: m.fit(t, k) for k in m.MODELS}
            for key, prediction in m.predict(p, fits).items():
                np.testing.assert_array_equal(
                    prediction, m.predict(replace(p, y=100 - p.y), fits)[key]
                )

    def test_score_units(self):
        t = m.make(fake(), False)
        perfect = ev.scores(t, t.y, {"correct": t.y})["correct"]
        self.assertEqual(perfect["rmse_pp"], 0)
        self.assertAlmostEqual(ev.gain(0.20, 0.15), 25)
        self.assertAlmostEqual(ev.compare(t, t.y, t.y, np.zeros_like(t.y))["gain"], 100)

    def test_numeric_routes(self):
        for a, b in [
            ([2, 4], [3, 4, 5]),
            ([5] * 10, [5]),
            ([3, 1, 2, 4], [2, 2, 1, 2, 1]),
        ]:
            self.assertAlmostEqual(audit.bottom(a, b), m.contrast([a, b]))
            self.assertAlmostEqual(
                audit.quadratic(a, b),
                m.simulate(np.log1p([np.quantile(x, 0.75) for x in [a, b]])),
            )

    def test_archived_replay(self):
        main = json.loads((ev.HERE / "results.json").read_text())["copies"]["main"]
        bundle = json.loads(replay.PATH.read_text())
        grid = replay.verify(bundle, main)
        self.assertEqual(grid["linked"][0], 0)
        self.assertEqual(grid["pooled"][0], 3)
        bundle["transfer"]["second"][-1][-1] += 1
        with self.assertRaises(ValueError):
            replay.verify(bundle, main)

    def test_demo(self):
        self.assertEqual(view.render(), (ev.HERE / "demo.html").read_text())
        self.assertEqual(view.render().count("<article>"), 4)

    def test_refit(self):
        x = m.make(fake(), False)
        audit.check_fit(x, "linked")
        w = m.weights(x.sample)[None, :]
        z = x.design("pooled")
        np.testing.assert_allclose(
            audit.many(z, x.y, w)[0].T, m.ridge(z, x.y, x.sample), atol=1e-10
        )


if __name__ == "__main__":
    unittest.main()
