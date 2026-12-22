"""Public-only instrument recovery, shortcut controls and invariance tests."""

import json
import math
import unittest
from statistics import fmean, pstdev
from unittest.mock import patch

from biotwinbench.discovery import frontier_instrument as instrument
from biotwinbench.discovery.inference_theory import _ridge


def _rmse(pred, truth):
    return math.sqrt(fmean((p - y) ** 2 for p, y in zip(pred, truth, strict=True)))


def _compare(seed):
    public, truth = instrument.make(seed)
    fit = instrument.reference(public)
    x, y = zip(*public["train"])
    center = list(map(fmean, zip(*x)))
    scales = list(map(pstdev, zip(*x)))

    def standardize(row):
        return [(v - m) / s for v, m, s in zip(row, center, scales)]

    train = [(standardize(row), label) for row, label in public["train"]]
    linear = _ridge(train, 24)

    def predict(row):
        nearest = sorted(train, key=lambda item: math.dist(row, item[0]))[:7]
        return (
            linear["bias"] + sum(t["coef"] * row[t["args"][0]] for t in linear["terms"]),
            fmean(label for _, label in nearest),
        )

    for domain, labels in truth.items():
        ridge, neighbors = zip(*(predict(standardize(row)) for row in public["test"][domain]))
        yield (
            domain,
            _rmse(fit[domain], labels),
            _rmse([fmean(y)] * 48, labels),
            _rmse(ridge, labels),
            _rmse(neighbors, labels),
        )


class InstrumentTests(unittest.TestCase):
    def test_family_aware_margin(self):
        for seed in range(12):
            for domain, reference, mean, ridge, neighbors in _compare(seed):
                with self.subTest(seed=seed, domain=domain):
                    self.assertLess(reference, 1e-5)
                    self.assertLess(reference, 0.7 * min(mean, ridge, neighbors))

    def test_packet_separation_and_precision(self):
        public, key = instrument.make(341)
        self.assertEqual(set(public), {"description", "train", "test"})
        self.assertEqual(set(public["test"]), {"shift", "reversal"})
        self.assertEqual(set(key), set(public["test"]))
        self.assertEqual(json.loads(json.dumps(public, allow_nan=False)), public)
        self.assertEqual(len(public["train"]), 384)
        self.assertEqual(instrument.make(341), (public, key))
        self.assertNotEqual(instrument.make(342)[1], key)
        x, y = zip(*public["train"])
        rows = list(x)
        labels = list(y)
        for domain, group in public["test"].items():
            self.assertEqual((len(group), len(key[domain])), (48, 48))
            rows.extend(group)
            labels.extend(key[domain])
        self.assertEqual(len(set(map(tuple, rows))), len(rows))
        self.assertTrue(all(len(row) == 24 for row in rows))
        self.assertTrue(
            all(type(v) is float and v == round(v, 7) for v in labels + [f for row in rows for f in row])
        )

    def test_uses_only_public_training_pairs(self):
        p, truth = instrument.make(1001)
        # Relabel and shuffle training pairs, reflect and shear the test sensors.
        relabeled = [[row, 1.25 - 2 * y] for row, y in reversed(p["train"])]
        remapped = {}
        for name, rows in p["test"].items():
            converted = []
            for row in reversed(rows):
                out = []
                for x, y in zip(row[::2], row[1::2]):
                    out.extend((2 * x + 0.6 * y + 0.4, 0.1 * x - 0.9 * y - 1.3))
                converted.append(out)
            remapped[name] = converted
        with (
            patch.object(instrument, "make", side_effect=AssertionError("generator access")),
            patch.object(instrument, "Random", side_effect=AssertionError("seed access")),
        ):
            fit = instrument.reference({"train": relabeled, "test": remapped})
        for name, labels in truth.items():
            self.assertLess(_rmse(fit[name], [1.25 - 2 * y for y in reversed(labels)]), 1e-5)
