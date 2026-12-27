import gzip
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from biotwinbench.simulators import telomere_boundary as m
from studies.telomere.boundary import reference, replay, sources, transfer

HERE = Path(__file__).resolve().parents[1] / "studies/telomere/boundary"


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(32, 16))
        self.y = rng.normal(size=(32, 3))
        self.g = np.repeat(np.arange(8), 4)
        self.data = (self.x, self.y, self.g, self.g % 4)

    def test_group_weights(self):
        np.testing.assert_allclose(m.weights([0, 0, 4]), [0.25, 0.25, 0.5])

    def test_copy_sign(self):
        a = m.forecast(self.data, self.data)
        b = m.forecast(self.data, (-self.x, self.y, self.g, self.g))
        for k in a:
            np.testing.assert_allclose(a[k], -b[k])

    def test_transfer_holdout(self):
        a = m.forecast(self.data, self.data)
        b = m.forecast(self.data, (self.x, self.y * 100, self.g, self.g))
        for k in a:
            np.testing.assert_allclose(a[k], b[k])

    def test_group_holdout(self):
        a = m.forecast(self.data)
        y = self.y.copy()
        y[self.g == 1] *= 100
        b = m.forecast((self.x, y, self.g, self.g))
        for k in a:
            np.testing.assert_allclose(a[k][self.g == 1], b[k][self.g == 1])

    def test_slope(self):
        y = self.x[:, [6]] * np.array([0.3, 0, -2.0])
        np.testing.assert_allclose(
            m.select(self.x[:, [6]], y, self.g), [[0.3, 0, -2]], atol=1e-10
        )

    def test_bootstrap(self):
        draw = np.array([[1] * 8, [2, 2, 0, 1, 0, 1, 1, 1]])
        cols = [6, 2]
        loss, beta = transfer.bootstrap(self.data, self.data, cols, draw, draw)
        np.testing.assert_allclose(
            beta[0], m.select(self.x[:, cols], self.y, self.g)[:, 0]
        )
        for i, w in enumerate(draw):
            err = (self.x[:, cols] @ beta[i] - self.y[:, 0]) ** 2
            self.assertAlmostEqual(loss[i], w @ m.means(err, self.g) / w.sum())

    def test_shared_and_depth(self):
        # Twins in a given arm are always paired. Losing either renders that arm unavailable.
        a = {(k, b"+", h): np.full((6, 7), 1 + h) for k in range(4) for h in [1, 2]}
        b = a.copy()
        del b[2, b"+", 2]
        x, y, _, c = m.pairs([(a, b, 0)])
        self.assertEqual(c.tolist(), [0, 1, 3])
        self.assertTrue(np.all(y < 0))
        self.assertTrue(np.allclose(x[:, 6], y[:, 0]))
        with self.assertRaises(ValueError):
            m.pairs([(a, b, 0)], 7)

    def test_input(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / ("S." + k + ".gz") for k in ("a", "b")]
            idx = {(b"ctg", b"+"): ("S", 1, 2, 3000, 1800)}
            for i, p in enumerate(paths):
                with gzip.open(p, "wb") as f:
                    f.write(
                        b"\t".join(sources.HEAD + [b"."] * 8 + [b"query_sequence"])
                        + b"\n"
                    )
                    for key in (b"overlap", str(i).encode()):
                        f.write(
                            b"\t".join(
                                [
                                    b"ctg",
                                    b"3000",
                                    b"+",
                                    b".",
                                    b".",
                                    b".",
                                    key,
                                    b".",
                                    b".",
                                    b"-2000",
                                    b"1600",
                                    b"3600",
                                ]
                                + [b""] * (8 + i)
                                + [b"N" * 3600]
                            )
                            + b"\n"
                        )
            a, b, n = sources.matched(*paths, idx)
            self.assertEqual(n, 1)
            for src in [a, b]:
                self.assertEqual(src[2, b"+", 1].shape, (1, 7))
                self.assertEqual(src[2, b"+", 1][0, 3], 1)

    def test_permuted_expectation(self):
        y = self.y[:, 0]
        z = self.x[:, 0]
        self.assertAlmostEqual(
            m.weights(self.g) @ (y * y + z * z),
            ((y - z) ** 2 + (y + z) ** 2).mean() / 2,
        )

    def test_reference(self):
        self.assertEqual(reference.FILE.split("/")[0], "pedigree")
        self.assertEqual(
            sources.molecule(b"platform/7/ccs"), sources.molecule(b"platform/7/extra")
        )

    def test_summary_integrity(self):
        a = json.loads((HERE / "results.json").read_text())
        b = json.loads((HERE / "transfer.json").read_text())
        self.assertEqual(len(json.loads((HERE / "sources.json").read_text())), 148)
        for v, k in [(a, "PLAN.md"), (b, "TRANSFER.md")]:
            self.assertEqual(sha256((HERE / k).read_bytes()).hexdigest(), v["plan"])
        z = a["cohorts"]["5"]["fiber"]
        self.assertEqual((z["samples"], z["ends"]), (21, 408))
        self.assertAlmostEqual(
            z["outcomes"]["span"]["comparisons"]["slope_vs_zero"]["gain"],
            b["refit"]["zero"][0],
        )
        self.assertLess(b["refit"]["assembly"][1], 0)
        self.assertFalse(replay.matches(b, dict(b, plan="")))
