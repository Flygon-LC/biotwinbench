"""Public-data comparators for fictional cross-site transfer."""
import json
from math import dist, isfinite, sqrt
from statistics import fmean, pstdev
import unittest

from biotwinbench.discovery import frontier_transport as transport


def _rmse(predicted, truth):
    return sqrt(fmean((v-y)**2 for v, y in zip(predicted, truth, strict=True)))


def _controls(p):
    cols = zip(*(x for x, _ in p["train"]))
    stats = [(fmean(xs), pstdev(xs)) for xs in cols]

    def standard(x):
        return [(v-mu)/sd for v, (mu, sd) in zip(x, stats)]

    vectors = [standard(x) for x, _ in p["train"]]
    outcomes = [y for _, y in p["train"]]
    beta = transport._fit([[1., *x] for x in vectors], outcomes, penalty=1.)

    def ridge(x):
        return beta[0] + sum(b*v for b, v in zip(beta[1:], x))

    def neighbors(x):
        pairs = sorted((dist(x, v), y) for v, y in zip(vectors, outcomes))
        return fmean(y for _, y in pairs[:7])

    result = {}
    for site, samples in p["test"].items():
        test = [standard(x) for x in samples]
        result[site] = {"mean": [fmean(outcomes)] * 48, "ridge": list(map(ridge, test)),
                        "knn": list(map(neighbors, test))}
    return result


class TestFrontierTransport(unittest.TestCase):
    def test_replay_schema_and_precision(self):
        p, truth = transport.make(334)
        self.assertEqual(transport.make(334), (p, truth))
        self.assertNotEqual(p, transport.make(21)[0])
        self.assertEqual(set(p), {"description", "train", "test"})
        self.assertIsInstance(p["description"], str)
        self.assertEqual(set(p["test"]), {"shift", "reversal"})
        self.assertEqual(set(truth), set(p["test"]))
        self.assertEqual(len(p["train"]), 420)
        xs, ys = map(list, zip(*p["train"]))
        for site in truth:
            self.assertEqual((len(p["test"][site]), len(truth[site])), (48, 48))
            xs.extend(p["test"][site])
            ys.extend(truth[site])
        self.assertTrue(all(isinstance(x, list) and len(x) == 20 for x in xs))
        self.assertEqual(len({tuple(x) for x in xs}), len(xs))
        self.assertTrue(all(type(y) is float for y in ys))
        self.assertTrue(all(isfinite(v) and round(v, 7) == v
                            for v in ys + [value for row in xs for value in row]))

    def test_reference_beats_public_controls(self):
        for seed in range(12):
            packet, truth = transport.make(seed)
            controls = _controls(packet)
            fitted = transport.reference(json.loads(json.dumps(packet)))
            for site, y in truth.items():
                with self.subTest(seed=seed, site=site):
                    error = _rmse(fitted[site], y)
                    for name, predictions in controls[site].items():
                        self.assertLess(error, .7 * _rmse(predictions, y), name)

    def test_proxy_reversal_and_learning(self):
        p, y = transport.make(89)

        def covariance(xs, labels):
            center = fmean(labels)
            return fmean(fmean(x[16:])*(v-center) for x, v in zip(xs, labels))

        self.assertGreater(covariance(*zip(*p["train"])), 0)
        self.assertLess(covariance(p["test"]["reversal"], y["reversal"]), 0)
        normal = transport.reference(p)
        for x in p["test"]["reversal"]:
            x[16:] = [0.] * 4
        self.assertEqual(transport.reference(p), normal)
        for row in p["train"]:
            row[1] *= -1
        flipped = transport.reference(p)
        for site in normal:
            for a, b in zip(normal[site], flipped[site]):
                self.assertAlmostEqual(a, -b, places=8)
