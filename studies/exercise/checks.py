"""Offline and synthetic checks for the exercise recovery study."""

import json
import unittest

from replay import check, entries, read, table
from round_rules import ROOT, parse, score


class Offline(unittest.TestCase):
    def test_exported_efforts(self):
        from export_site import export

        d = json.loads(export())
        rows = d["ranked"] + d["incomplete"]
        self.assertEqual(
            {r["id"]: r["requested_effort"] for r in rows},
            {m["id"]: m["reasoning_effort"] for m in read("roster.json")},
        )
        for r in rows:
            del r["requested_effort"]
            for key in ("tokens", "within", "weights"):
                r.pop(key, None)
        del d["moments"]
        self.assertEqual(d, read("board.json"))

    def test_shape(self):
        a = [[10, 0, 1, 5]] * 6
        self.assertEqual(parse("```json\n" + json.dumps(a) + "\n```"), a)
        for bad in [
            a[:-1],
            [[0] * 4] * 6,
            [[1, 2, 3, True]] * 6,
            [[0, 1, 2, 101]] * 6,
            [[1, 1, 1, -1]] * 6,
            [[1, 1, 1, 4.1]] * 6,
        ]:
            self.assertRaises(ValueError, parse, json.dumps(bad))
        self.assertRaises(ValueError, parse, "text " + json.dumps(a))

    def test_quadratic(self):
        # Errors from the two forecasters cancel for a balanced blend.
        c = [[1, -1], [-1, 1]]
        cov = [[[c, c]] * 6] * 2
        self.assertEqual(score([[1, 0]] * 6, cov), [50] * 24)
        self.assertEqual(score([[5, 5]] * 6, cov), [100] * 24)

    def test_archived(self):
        if not (ROOT / "board.json").exists():
            self.skipTest("before freeze")
        check()
        board = table()
        self.assertEqual(len(board["ranked"]) + len(board["incomplete"]), 36)
        self.assertEqual(board["controls"]["own"]["overall"], 50)
        for r in board["ranked"]:
            self.assertEqual(len(r["runs"]), 5)
            self.assertAlmostEqual(r["overall"], sum(r["runs"]) / 5)
            self.assertAlmostEqual(r["overall"], (r["first"] + r["second"]) / 2)
            self.assertAlmostEqual(r["overall"], (r["full"] + r["missing"]) / 2)
        bad = read("sealed.json")
        bad[0]["round"] = 2
        self.assertRaises(ValueError, entries, read("roster.json"), bad)


class Local(unittest.TestCase):
    def test_mask_and_fit(self):
        import numpy as np

        from physiology import features, forecast

        rng = np.random.default_rng(37)
        n = 120
        demo = rng.normal(size=(n, 6))
        h = rng.normal(size=(n, 3, 3))
        y = rng.normal(size=(n, 2, 3))
        for j in range(3):
            hp = h.copy()
            hp[:, 1:, j] += 90
            for own in [True, False]:
                x, s = features(demo, h, j, True, own)
                xp, sp = features(demo, hp, j, True, own)
                np.testing.assert_array_equal(x, xp)
                np.testing.assert_array_equal(s, sp)
        p = forecast((demo, h, y, None), (demo[:20], h[:20]))
        q = forecast((demo, hp, y, None), (demo[:20], hp[:20]))
        np.testing.assert_allclose(p[:, 5], q[:, 5])
        np.testing.assert_allclose(p[:, 0, :, [0, 4]], q[:, 0, :, [0, 4]])
        self.assertFalse(np.allclose(p[:, 2], q[:, 2]))
        self.assertEqual(p.shape, (20, 6, 2, 6))

    def test_cluster(self):
        import numpy as np

        from analyze import clusters
        from physiology import products

        rng = np.random.default_rng(71)
        e = rng.normal(size=(9, 6, 2, 6))
        # A single PSU per stratum yields the original sample on every draw.
        group = np.array([[1, 1]] * 4 + [[2, 1]] * 5)
        moments = clusters(e, group, rng)
        for i in [0, 277, 3999]:
            np.testing.assert_allclose(moments[i], products(e))


if __name__ == "__main__":
    unittest.main()
