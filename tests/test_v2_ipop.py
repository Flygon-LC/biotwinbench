"""Synthetic fixtures exercise temporal ordering and aggregate confidentiality."""

import copy
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import build_v2_ipop as ipop


def events(days):
    visits = {}
    rows = []
    for i, day in enumerate(days):
        key = f"visit-{i}"
        visits[key] = {
            "SubjectID": "portal",
            "CollectionDate": str(day),
            "Event": "Healthy",
        }
        rows.append(
            {
                "SubjectID": "clinical",
                "VisitID": key,
                "CL4": "Healthy",
                **dict.fromkeys(ipop.NAMES, str(day)),
            }
        )
    return visits, rows


def sample(n):
    return [[n + visit + col for col in range(6)] for visit in range(4)]


class IpopTest(unittest.TestCase):
    def test_prefers_closest_spacing_then_earliest_days(self):
        visits, rows = events([180, 720, 0, 350, 360, 540, 1100])
        selected = ipop.trajectories(visits, rows)["portal"]
        self.assertEqual([v[0] for v in selected], [0, 180, 360, 540])
        rows[4]["ALT"] = "<15"
        self.assertEqual(
            [v[0] for v in ipop.trajectories(visits, rows)["portal"]],
            [0, 180, 350, 540],
        )
        self.assertFalse(ipop.trajectories(*events([0, 89, 180, 360])))
        self.assertFalse(ipop.trajectories(*events([0, 90, 180, 451])))
        self.assertTrue(ipop.trajectories(*events([0, 90, 180, 450])))

    def test_visit_exclusions_and_conflicting_ids(self):
        visits, rows = events([0, 180, 360, 540])
        self.assertFalse(ipop.trajectories(visits, rows + rows[:1]))
        for field, value in [("WBC", "NaN"), ("CR", "NA"), ("ALT", ""), ("CL4", "Ill")]:
            self.assertFalse(
                ipop.trajectories(visits, rows[:3] + [{**rows[3], field: value}])
            )
        visits["visit-0"]["Event"] = "Ill"
        self.assertFalse(ipop.trajectories(visits, rows))
        rows[1]["SubjectID"] = "other"
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            ipop.trajectories(visits, rows)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ipop.trajectories(*events([0, 180, 360, 360, 540]))

    def test_split_independent_of_order_and_values(self):
        people = {str(k): sample(k) for k in range(54)}
        halves = ipop.split(people)
        self.assertEqual([len(g) for g in halves], [27, 27])
        keys = sorted(people, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
        self.assertEqual(halves[0] + halves[1], [people[k] for k in keys])
        self.assertEqual(halves, ipop.split(dict(reversed(list(people.items())))))
        people[keys[0]] = sample(-1)
        self.assertEqual(ipop.split(people)[1], halves[1])

    def test_moments_and_development_only_scaling(self):
        train = [sample(0), sample(2)]
        test = [sample(7), sample(10)]
        a, b = ipop.panels(train, test)
        panel = a["ipop"]
        self.assertEqual(set(panel), {"n", "mean", "sd", "moment", "names"})
        self.assertEqual(panel["mean"], [j + 1.5 for j in range(6)])
        self.assertEqual(panel["sd"], [round(1.25**0.5, 9)] * 6)
        m = panel["moment"]
        self.assertEqual(len(m), 25)
        self.assertEqual(m, [list(row) for row in zip(*m, strict=True)])
        self.assertEqual(m[0][0], 1.0)
        self.assertAlmostEqual(m[1][0], -0.5 / 1.25**0.5)
        self.assertAlmostEqual(m[1][19], ((-1.5 * 1.5) + (0.5 * 3.5)) / (2 * 1.25))
        changed = copy.deepcopy(train)
        changed[0][3][0] += 100
        aa, bb = ipop.panels(changed, test)
        self.assertEqual(bb, b)
        self.assertNotEqual(aa, a)
        self.assertEqual(
            [row[:13] for row in aa["ipop"]["moment"][:13]],
            [row[:13] for row in m[:13]],
        )
        test[1][0][1] += 90
        self.assertEqual(ipop.panels(train, test)[0], a)
        self.assertNotEqual(ipop.panels(train, test)[1], b)

    def test_refuses_wrong_download(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / ipop.VISITS).write_text("wrong")
            with self.assertRaisesRegex(ValueError, "source digest"):
                ipop.build(Path(tmp))
