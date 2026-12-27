import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_repeat as model
from studies.telomere.repeat import audit, replay, sources, transfer, view, visibility


def example():
    rng = np.random.default_rng(132)
    values = {k: rng.normal(size=10) for k in ("ont", "assembly", "target", "distance")}
    return dict(
        values,
        tech=rng.normal(size=(10, 3)),
        group=np.array([0, 1, 1, 2, 3, 4, 5, 6, 7, 8]),
        chrom=np.array([1, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
    )


class RepeatTest(unittest.TestCase):
    def test_identity(self):
        docs = replay.read()
        replay.check(docs)
        docs["results"]["tests"]["main"]["rmse"]["sensor"] += 1
        with self.assertRaises(ValueError):
            replay.check(docs)

    def test_offline(self):
        text = view.render()
        self.assertEqual((sources.HERE / "demo.html").read_text(), text)
        self.assertNotIn("@panels@", text)
        self.assertNotIn("fetch(", text)

    def test_boundaries(self):
        data = example()
        w = model.equal_groups(data["group"])
        np.testing.assert_allclose(w.sum(1), 1)
        self.assertEqual(w[1, 1], 0.5)
        data["tech"][0, 2] = np.nan
        with self.assertRaises(ValueError):
            model.predict(data)

    def test_heldout(self):
        data = example()
        a = model.predict(data)
        data["target"][1:3] += 100
        b = model.predict(data)
        for k in a:
            np.testing.assert_allclose(a[k][1:3], b[k][1:3])

    def test_block_drops_whole_samples(self):
        data = example()
        a = model.predict(data, block=True)
        data["target"][2] += 1000
        b = model.predict(data, block=True)
        for k in a:
            self.assertAlmostEqual(a[k][0], b[k][0])
        self.assertAlmostEqual(a["mean"][0], np.mean(data["target"][3:]))

    def test_self_prediction(self):
        for k in ["ont", "assembly"]:
            self.assertEqual(
                set(model.predict(example(), k)),
                {"mean", "mean_offset", "mean_free", "distance", "zero"},
            )

    def test_augmented(self):
        audit.verify_fit(example())

    def test_signs(self):
        a = np.array([3, -1, 3, 2, 1])
        tail = sum(a @ s >= sum(a) for s in itertools.product([1, -1], repeat=len(a)))
        self.assertEqual(audit.chance(a), [tail, 32, tail / 32])

    def test_transfer_leak(self):
        rng = np.random.default_rng(243)
        y = rng.normal(size=12)
        mat = rng.uniform(size=(2, 24, 24))

        def design():
            return transfer.features(
                [((np.arange(12), y, y), mat)], np.arange(12) < 10, np.ones((1, 12)), 0
            )[0]

        before = design()
        y[[0, 10, 11]] += 10
        after = design()
        np.testing.assert_allclose(before[:, 0], after[:, 0])
        y[0] -= 10
        np.testing.assert_allclose(before, design())
        self.assertGreater(np.max(abs(before[:, 1:] - after[:, 1:])), 0.01)

    def test_opportunity(self):
        a = {
            (f"chr{k}p", str(h)): np.full((3, 1), 4 + h)
            for k in [1, 2, 3]
            for h in [1, 2]
        }
        t = visibility.controls((a, a), {("chr2p", "2")}, 1, 5)
        self.assertEqual(t[0], 1)
        np.testing.assert_array_equal(t[2:6], [0, 0, 0, 1])
        self.assertFalse(visibility.controls((a, a), {}, 1, 6).any())

    def test_median_denominator(self):
        keys = [("chr1q", "1")]
        rows = {keys[0]: [30], ("chr2q", "1"): [15], ("chr2q", "2"): [5, 5]}
        self.assertEqual(sources.pool(rows, keys)[0], [(25, 500), (15, 100), (15, 100)])

    def test_wrong_public_file(self):
        with tempfile.TemporaryDirectory() as dest:
            p = Path(dest)
            (p / sources.LABELS).write_bytes(b"")
            with self.assertRaises(ValueError):
                sources.fetch(p, sources.LABELS, False)
