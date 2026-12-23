"""Offline BioTwinBench 3.0 checks using invented rows and the development packet."""

import json
import math
import unittest
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from biotwinbench.challenge import transfer_engine as engine
from scripts import build_transfer as builder
from scripts import build_v3_physical as physical
from scripts import build_v3_vitals as vitals

ROOT = Path(__file__).resolve().parents[1] / "evals" / "transfer_v3"
ROWS = [[1, 2, -1, 4, 3, 7, 2, 8, 1], [1, -2, 3, -1, 2, 1, 5, 0, -2]]
RULE = {
    "bias": [0.5, -0.25],
    "level": [[-0.25, 0.5], [-0.125, 0.25]],
    "velocity": [[0.5, -0.25], [0.25, 0.5]],
}


def synthetic_packet(rows=ROWS):
    panel = {"channels": ["x", "y"], "steps": 2, "moment": builder.moment(rows)}
    return {
        "packet_id": "toy",
        "panels": {k: panel for k in engine.PANELS},
        "crypt": {"moment": builder.moment([[1, 2, 4], [-1, 4, 1]])},
    }


def simulate(row, mask=None, isolated=False):
    """Apply the two scalar equations to one history, without composing linear maps."""
    _, a, b, x, y = row[:5]
    if mask == "x":
        a = x = 0
    if mask == "y":
        b = y = 0
    future = []
    for _ in range(2):
        nx = 0.5 + 0.75 * x + 0.5 * (x - a)
        ny = -0.25 + 1.25 * y + 0.5 * (y - b)
        if not isolated:
            nx += 0.5 * y - 0.25 * (y - b)
            ny += -0.125 * x + 0.25 * (x - a)
        future.extend([nx, ny])
        a, b, x, y = x, y, nx, ny
    return future


class TransferEngineTest(unittest.TestCase):
    def test_development_starter_and_one_visit_mobility(self):
        packet = json.loads((ROOT / "packet.json").read_bytes())
        starter = engine.starter(packet)
        self.assertEqual(starter, json.loads((ROOT / "starter.json").read_bytes()))
        self.assertEqual(packet["weights"], engine.WEIGHTS)
        self.assertEqual(
            engine.development(packet, starter),
            {"score": 50, "parts": dict.fromkeys(engine.WEIGHTS, 50)},
        )
        mobility = packet["panels"]["mobility"]
        # With one history, velocity is zero even with nonzero coefficients.
        self.assertEqual(
            engine.rollout(mobility, RULE),
            [[0.5, 0.75, 0.5], [-0.25, -0.125, 1.25]],
        )
        trend = engine.predictions(packet, starter, "trend")
        self.assertEqual(
            trend["mobility"], engine.predictions(packet, starter)["mobility"]
        )
        self.assertEqual(trend["trajectory"][3][:7], [0, -2, 0, 0, 3, 0, 0])

    def test_bounds_and_structure(self):
        packet = synthetic_packet()
        answer = engine.starter(packet)
        answer.update(hypothesis="a" * 1500, telomere=[-4, 4.0])
        engine.validate(packet, answer)
        for value in (-4.001, 4.001, True, "1", None, math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                engine.validate(packet, answer | {"polymerase": [0, value]})
        for edit in (
            {"hypothesis": " "},
            {"hypothesis": "x" * 1501},
            {"packet_id": "wrong"},
            {"extra": []},
            {"models": {}},
            {"telomere": [0]},
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                engine.validate(packet, answer | edit)
        answer["models"]["trajectory"]["velocity"][1].append(0)
        with self.assertRaises(ValueError):
            engine.validate(packet, answer)

    def test_recursive_forecasts_masks_and_weighted_scores_against_rows(self):
        packet = synthetic_packet()
        answer = engine.starter(packet)
        answer["models"]["trajectory"] = RULE
        answer.update(telomere=[0.5, 1.5], polymerase=[-0.5, 1])
        moments = {k: p["moment"] for k, p in packet["panels"].items()}
        moments["crypt"] = packet["crypt"]["moment"]
        for isolated in (False, True):
            result, losses = engine.evaluate(packet, moments, answer, isolated=isolated)
            points = []
            for masked in (False, True):
                for j, channel in enumerate("xyxy"):
                    errors, reference = [], []
                    for row in ROWS:
                        pred = simulate(row, channel if masked else None, isolated)
                        last = 0 if masked else row[3 + j % 2]
                        errors.append((pred[j] - row[5 + j]) ** 2)
                        reference.append((last - row[5 + j]) ** 2)
                    self.assertEqual(losses["trajectory"][len(points)], fmean(errors))
                    points.append(100 * sum(reference) / (sum(reference) + sum(errors)))
            trajectory = round(0.75 * fmean(points[:4]) + 0.25 * fmean(points[4:]), 6)
            # Crypt residuals are (-0.5, 4.5) and (1.5, -2.5), respectively.
            self.assertEqual(losses["telomere"], [10.25])
            self.assertEqual(losses["polymerase"], [4.25])
            telo = round(100 * 8.5 / (8.5 + 10.25), 6)
            pol = round(100 * 10 / (10 + 4.25), 6)
            parts = dict.fromkeys(engine.WEIGHTS, 50)
            parts.update(trajectory=trajectory, telomere=telo, polymerase=pol)
            self.assertEqual(result["parts"], parts)
            expected = (25 * trajectory + 55 * 50 + 10 * telo + 10 * pol) / 100
            self.assertEqual(result["score"], round(expected, 6))

    def test_ridge_refits_each_mask_and_shrinks_toward_latest_level(self):
        # Earlier readings are perfectly anticorrelated and orthogonal to x and y.
        # The second x target is 2 + a + x + 2y. Centered x,y have covariance
        # [[1, 2], [2, 5]] and cross moments [5, 12] with this target.
        rows = [
            [1, a, -a, x, y, 0, 0, 2 + a + x + 2 * y, 0]
            for a, x, y in [(1, 0, -3), (-1, 0, -1), (-1, 2, 1), (1, 2, 3)]
        ]
        packet = synthetic_packet(rows)
        packet["crypt"]["moment"] = [[4, 0, 2], [0, 9, 3], [2, 3, 5]]
        answer = engine.starter(packet)
        joint = engine.predictions(packet, answer, "ridge")
        local = engine.predictions(packet, answer, "local")
        # Add 0.1 to the slope diagonals and to the RHS for the latest x.
        det = 1.1 * 5.1 - 4
        x = (5.1 * 5.1 - 2 * 12) / det
        y = (1.1 * 12 - 2 * 5.1) / det
        for maps, j, expected in [
            (joint, 2, [3 - x, 1 / 2.1, -1 / 2.1, x, y]),
            (joint, 6, [3, 0, -1 / 1.1, 0, 12 / 5.1]),
            (local, 2, [3 - 5.1 / 1.1, 1 / 1.1, 0, 5.1 / 1.1, 0]),
            (local, 6, [3, 0, 0, 0, 0]),
        ]:
            row = maps["trajectory"][j]
            for got, target in zip(row[:5], expected, strict=True):
                self.assertAlmostEqual(got, target)
            self.assertEqual(row[5:], [0, 0, -1, 0])
        self.assertEqual(joint["telomere"], [[2 / 4.4, 3 / 9.9, -1]])
        self.assertEqual(local["polymerase"], [[0, -1, 0]])

    def test_invalid_moments_and_reference(self):
        self.assertEqual(engine.mse([[-1e-12]], [1]), 0)
        for moment in ([[1, 2]], [[-1]], [[math.nan]], [[1], [2]]):
            with self.subTest(moment=moment), self.assertRaises(ValueError):
                engine.mse(moment, [1])
        with self.assertRaises(ValueError):
            engine.points(0, 1)
        with self.assertRaises(ValueError):
            engine.solve([[1, 1], [1, 1]], [1, 1])


class TransferBuilderTest(unittest.TestCase):
    def test_only_pooled_history_sets_population_scale(self):
        group = {
            "a": [(2, 6), (6, 8), (10, 11), (0, 20)],
            "b": [(2, 8), (6, 6), (40, 100), (8, 7)],
        }
        vectors, scale = builder.physical_vectors(group)
        self.assertEqual(scale, [2, 1])
        self.assertEqual(vectors[0], [1, -1, -1, 1, 1, 3, 4, -2, 13])
        self.assertEqual(vectors[1], [1, -1, 1, 1, -1, 18, 93, 2, 0])
        moment = builder.moment(vectors)
        self.assertEqual(moment[0][5], 10.5)
        self.assertEqual(moment[2][6], (93 - 4) / 2)

    def test_contrasts_exclude_self_and_weight_donors_equally(self):
        group = {"a": [(1, 4, 2), (3, 1, 2)], "b": [(2, 1, 7), (2, 3, 5), (2, 5, 3)]}
        panel, clusters = builder.crypt_panel(group)
        self.assertEqual(clusters[0], [[-2, 3, 0], [2, -3, 0]])
        self.assertEqual(clusters[1], [[0, -3, 3], [0, 0, 0], [0, 3, -3]])
        self.assertEqual(panel["donors"], 2)
        self.assertEqual(panel["crypts"], 5)
        self.assertEqual(panel["moment"], [[2, -3, 0], [-3, 7.5, -3], [0, -3, 3]])

    def test_molecular_groups_and_log_column_order(self):
        crypt = builder.build_v2_crypt
        rows = [
            {"C": donor, "F": variant, "L": "2", "N": "3", "R": "5"}
            for donor, variant in [
                ("a", "POLE L424V"),
                ("b", "POLD1 S478N"),
                ("c", "POLD1 D316N"),
            ]
        ]
        with (
            patch.object(Path, "read_bytes", return_value=b"toy"),
            patch.object(builder, "digest", return_value=crypt.SHA256),
            patch.object(crypt, "_rows", return_value=rows),
            patch.object(crypt, "_aggregate") as check_inventory,
        ):
            train, test = builder.molecular(Path("invented"))
        check_inventory.assert_called_once_with(rows)
        logs = [(math.log(2), math.log(3), math.log(5))]
        self.assertEqual(train, {"a": logs})
        self.assertEqual(test, {"b": logs, "c": logs})

    def test_blood_keeps_four_visits_but_only_three_common_assays(self):
        mayo = "id,day,bili,albumin,platelet,protime\n"
        stanford = "VisitID\tSubjectID\tCL4\tTBIL\tALB\tPLT\n"
        visits = {}
        for i in range(4):
            mayo += f"a,{365 * i},2,4,120,12\nb,{365 * i},2,4,120,NA\n"
            stanford += f"{i}\talias\tHealthy\t3\t5\t{200 + i}\n"
            visits[str(i)] = {
                "SubjectID": "c",
                "Event": "Healthy",
                "CollectionDate": 180 * i,
            }
        with (
            patch.object(Path, "read_bytes", return_value=mayo.encode()),
            patch.object(
                builder, "digest", return_value=builder.build_v2_clinical.PBC_SHA256
            ),
            patch.object(builder.ipop, "_source", side_effect=["", stanford]),
            patch.object(builder.ipop, "_metadata", return_value=visits),
        ):
            train, test = builder.blood(Path("invented"))
        self.assertEqual(train, {"a": ((math.log(2), 4, math.log(120)),) * 4})
        self.assertEqual(
            test, {"c": tuple((math.log(3), 5, math.log(200 + i)) for i in range(4))}
        )

    def test_rancho_eligibility_units_and_disjoint_hash_split(self):
        row = {
            "V7ST_FAT": 15000,
            "V8ST_FAT": 16000,
            "V9SBFAT": 17000,
            "V10ST_FAT": 18000,
            "v8up_go_av": 6,
            "v9up_go_av": 8,
        }
        for v in range(7, 11):
            row[f"v{v}grip"] = 20 + v
            row[f"stleanV{v}"] = 40000 + v * 1000
        rows = dict.fromkeys(["3", "1", "2"], row)
        rows["4"] = row | {"V9SBFAT": None}
        rows["5"] = row | {"v8grip": 0}
        rows["6"] = row | {"v9grip": math.inf}
        with (
            patch.object(Path, "read_bytes", return_value=b"toy"),
            patch.object(
                physical,
                "SHA256",
                dict.fromkeys(physical.SHA256, sha256(b"toy").hexdigest()),
            ),
            patch.object(physical.linked, "_read", side_effect=[rows, {}]),
        ):
            panels = physical.build(Path("invented"))
        dev, test = panels["trajectory"]
        keys = sorted(sha256(f"v3|{i}".encode()).hexdigest() for i in range(1, 4))
        self.assertEqual(list(dev), keys[:1])
        self.assertEqual(list(test), keys[1:])
        self.assertEqual(
            dev[keys[0]], ((27, 47, 15), (28, 48, 16), (29, 49, 17), (30, 50, 18))
        )
        self.assertEqual(
            panels["mobility"][1],
            {physical._key("4"): ((28, math.log(6)), (29, math.log(8)))},
        )

    def test_kosovo_requires_complete_linked_inputs_before_projection(self):
        row = {
            "Handgrip at baseline": 31,
            "Handgrip at follow up": 30,
            "Up and go at baseline": 6,
            "Up and go at follow up": 7,
            "30s chair stand at baseline": 15,
            "30s chairstand at follow up": 14,
            "6MWT at baseline": 430,
            "6MWT at follow up": 400,
            "Age at baseline": 70,
            "Gender": 1,
            "BMI at baseline": 23,
            **dict.fromkeys(physical.linked.VARIANTS, 1),
        }
        rows = {
            "a": row,
            "b": row | {"BMI at baseline": None},
            "c": row | {"rs4588_GC_1": 4},
        }
        self.assertEqual(
            list(physical._kosovo(rows).values()),
            [((31, math.log(6)), (30, math.log(7)))],
        )

    def test_vitals_age_windows_and_independent_missingness(self):
        rows = [
            {"Age": "65", "HR": 60 + i, "O2Sat": 99, "MAP": 70, "Resp": 16}
            for i in range(24)
        ]
        rows[0]["HR"] = "NaN"
        rows[1]["O2Sat"] = "NaN"
        rows[6]["Resp"] = 22
        self.assertEqual(
            vitals.windows(iter(rows + [{}])),
            (
                (63, 99, 70, 16),
                (68.5, 99, 70, 17),
                (74.5, 99, 70, 16),
                (80.5, 99, 70, 16),
            ),
        )
        self.assertIsNone(vitals.windows(rows[:23]))
        for age in (64.99, math.nan, math.inf):
            self.assertIsNone(vitals.windows([rows[0] | {"Age": age}, *rows[1:]]))
        for value in (math.nan, math.inf, 0, -1):
            missing = [r | {"MAP": value} for r in rows[12:18]]
            self.assertIsNone(vitals.windows(rows[:12] + missing + rows[18:]))

    def test_vitals_pinned_file_ranges(self):
        for site, first, last in (
            ("A", "p000001", "p002000"),
            ("B", "p100001", "p102000"),
        ):
            paths = list(vitals._paths("invented", site))
            self.assertEqual(len(paths), 2000)
            self.assertEqual((paths[0].stem, paths[-1].stem), (first, last))
            self.assertEqual(paths[0].parent.name, f"training_set{site}")
