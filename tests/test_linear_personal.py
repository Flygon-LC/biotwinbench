"""Check that the exploratory simulator comparison uses only early inputs."""

import unittest

from biotwinbench.challenge import personal
from biotwinbench.challenge.twin_v2 import read
from scripts.linear_personal import compare, level_only, replacement, transform_moment


class LinearControl(unittest.TestCase):
    def test_fit_and_transfer_without_simulator_or_outcome_at_test(self):
        def moments(rows):
            columns = list(zip(*rows, strict=True))
            return [
                [
                    sum(a * b for a, b in zip(x, y, strict=True)) / len(rows)
                    for y in columns
                ]
                for x in columns
            ]

        train = [[1, x, 2 * x + 3, 5 - x] for x in range(-2, 3)]
        panel = {"features": ["level:x", "original:x4"], "moment": moments(train)}
        transform = replacement(panel)
        self.assertEqual(transform[2], [3, 2, 0, 0])
        self.assertEqual(transform[3], [0, 0, 0, 1])
        held = [[1, 3, 1000, -1], [1, -3, -22, 40]]
        expected = [[1, 3, 9, -1], [1, -3, -3, 40]]
        self.assertEqual(transform_moment(moments(held), transform), moments(expected))
        self.assertEqual(
            transform,
            replacement(panel | {"moment": moments([r[:3] + [0] for r in train])}),
        )

    def test_level_only_ignores_other_features_and_uses_train_scale(self):
        packet, _, held, _ = personal.verify(personal.default_root())
        before = level_only(packet, held)
        for panel in packet["panels"].values():
            for j, feature in enumerate(panel["features"], 1):
                if not feature.startswith("level:"):
                    for i in range(len(panel["moment"])):
                        panel["moment"][j][i] = panel["moment"][i][j] = 0
        self.assertEqual(before, level_only(packet, held))
        self.assertEqual(before["score"], 53.407857)

    def test_diagnostic_only_reproduces_all_full_and_restricted_physical_scores(self):
        root = personal.default_root()
        table = compare(root)
        self.assertEqual(table, read(root / "linear.json"))
        self.assertEqual(
            table["fable_physical_without_simulator_lighter_grip_penalty"], 54.125133
        )
        diagnostic = read(root / "diagnostics.json")
        for slug, values in table["physical"].items():
            self.assertEqual(
                values["original_features"],
                diagnostic[slug]["full"]["parts"]["physical"],
            )
            if slug != "ridge":
                self.assertEqual(
                    values["no_simulator"],
                    diagnostic[slug]["restricted"]["parts"]["physical"],
                )
