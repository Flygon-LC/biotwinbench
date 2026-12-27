"""Tests of the methylation analysis, with synthetic data only."""

import unittest
from hashlib import sha256

from studies.telomere.host import preflight as h
from studies.telomere.host.sources import select


class TestHost(unittest.TestCase):
    def test_stream(self):
        data = b"probeID,id\r\ncg1,0.4\r\ncg12,0.5\ncg3,0.8"
        digest = sha256(data).hexdigest()
        for k in range(len(data) + 1):
            self.assertEqual(
                select([data[:k], data[k:]], ["cg1", "cg3"], digest),
                b"probeID,id\r\ncg1,0.4\r\ncg3,0.8\n",
            )
        with self.assertRaises(ValueError):
            select([data[:-1]], ["cg1"], digest)

    def test_plan(self):
        self.assertEqual(sha256((h.HERE / "PLAN.md").read_bytes()).hexdigest(), h.PLAN)

    def test_mass_and_count(self):
        weights = dict.fromkeys(range(10), 1)
        self.assertFalse(h.coverage(weights, [set(range(9))])["fails"])
        self.assertTrue(
            h.coverage(weights, [set(range(9)), set(range(1, 10))])["fails"]
        )
        weights[9] = -4
        self.assertTrue(h.coverage(weights, [set(range(9))])["fails"])

    def test_repeats(self):
        row = {
            "randID": "1_R_1_1",
            "AgeDonorAtTX": "30",
            "AgeRecipAtTX": "50",
            "AgeCells": "31",
            "YrsAfterReceivingTX": "1",
        }
        self.assertEqual(
            h.count([row, dict(row, randID="1_R_2_1")])["wide_groups"], [1, 0]
        )
        with self.assertRaises(ValueError):
            h.count([row, dict(row, randID="1_R_6_1")])
