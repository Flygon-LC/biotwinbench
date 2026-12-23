"""Exercise repeated splits without real observations."""

import unittest

from biotwinbench.challenge.linked_engine import DEFAULT
from scripts.linked_stability import repeat


class SplitStability(unittest.TestCase):
    def test_ties_and_failed_repeats(self):
        packet = {
            "packet_id": "test",
            "panels": {
                "study": {
                    "count": 34,
                    "clinical": ["x", "age"],
                    "extra": ["z"],
                    "targets": ["y"],
                    "binary": False,
                }
            },
        }
        rows = {
            "study": [(str(i), [i, i % 7], [i % 4], [i + i % 5]) for i in range(34)]
        }
        valid = {"packet_id": "test", "hypothesis": "toy", "rules": {"study": DEFAULT}}
        entries = {"a": valid, "b": valid}
        result = repeat(packet, rows, "seed", entries, 3)
        self.assertEqual(result["followup_leads"], {"a": 3, "b": 3})
        self.assertEqual(result, repeat(packet, rows, "seed", entries, 3))
        self.assertGreater(
            len({r["scores"]["a"]["followup"] for r in result["repeats"]}), 1
        )
        entries["b"] = valid | {"rules": {"study": DEFAULT | {"penalty": -1}}}
        failed = repeat(packet, rows, "seed", entries, 1)
        self.assertIsNone(failed["repeats"][0]["scores"]["b"])
        self.assertEqual(failed["followup_leads"], {"a": 0, "b": 0})
