"""Synthetic participant checks for the linked forecast engine and fold builder."""

import hashlib
import math
import unittest
from statistics import fmean, pstdev

from biotwinbench.challenge import linked_engine as engine
from scripts import build_linked_panel as builder

SEED = "invented"
PANELS = {
    name: {
        "count": count,
        "clinical": ["a", "b", "age"],
        "extra": ["marker"],
        "binary": binary,
        "targets": ["flag"] if binary else ["a", "b"],
    }
    for name, count, binary in (("change", 27, False), ("status", 32, True))
}
PACKET = {"packet_id": "toy", "panels": PANELS}


def answer(**edits):
    return {
        "packet_id": "toy",
        "hypothesis": "Synthetic trial",
        "rules": {s: engine.DEFAULT | edits for s in PANELS},
    }


def people(panel):
    rows = []
    for i in range(panel["count"]):
        a, b, marker = 10 + i % 6, 40 + i % 7, i % 5
        follow = [a + 2 * marker - i % 4, b + 20 * (i % 3) - 12]
        if panel["binary"]:
            follow = [int(marker > 2 or i % 6 == 0)]
        rows.append((str(i), [a, b, 60 + i], [marker], follow))
    return rows


class LinkedFoldTest(unittest.TestCase):
    def test_hash_order_and_five_disjoint_folds(self):
        rows = people(PANELS["change"])
        for data in (rows, rows[::-1]):
            order = sorted(
                (r[0] for r in data),
                key=lambda k: hashlib.sha256(f"invented|change|{k}".encode()).digest(),
            )
            folds = list(builder.split(data, "change", SEED))
            self.assertEqual(len(folds), 5)
            for j, (train, held) in enumerate(folds):
                self.assertEqual({data[i][0] for i in held}, set(order[j::5]))
                self.assertEqual(sorted(train + held), list(range(len(data))))
        for invalid in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                builder.aggregate(invalid, "change", SEED, PANELS["change"])

    def test_clip_then_recenter_training_only(self):
        train = list(range(20))
        x = [*range(19), 1000]
        bound = fmean(x) + 3 * pstdev(x)
        clipped = x[:-1] + [bound]
        z, mean, sd = builder.standardize(x + [1e9, -1e9], train, True)
        self.assertAlmostEqual(mean, fmean(clipped))
        self.assertAlmostEqual(sd, pstdev(clipped))
        self.assertAlmostEqual(z[-2], z[19])
        self.assertAlmostEqual(z[-1] * sd + mean, fmean(x) - 3 * pstdev(x))
        self.assertEqual(
            builder.standardize([4, 4, 9], [0, 1], True), ([0, 0, 3], 4, 1)
        )

    def test_held_out_changes_do_not_affect_training(self):
        for name, panel in PANELS.items():
            rows = people(panel)
            original = builder.aggregate(rows, name, SEED, panel)[0]
            train, held = next(builder.split(rows, name, SEED))
            for i in held:
                rows[i][1][0] += 100
                rows[i][2][0] += 100
                rows[i][3][0] = 1 - rows[i][3][0]
            altered = builder.aggregate(rows, name, SEED, panel)[0]
            for key in ("train", "mean", "sd"):
                self.assertEqual(original[key], altered[key])
            self.assertNotEqual(original["test"], altered["test"])
            if not panel["binary"]:
                cols, _, _ = builder.columns(rows, False, train)
                # Changes use the original baseline, even beyond the clipping bound.
                self.assertLess(min(cols[-2][i] for i in held), -10)


class LinkedPolicyTest(unittest.TestCase):
    def test_schema_and_expressions(self):
        valid = answer()
        for invalid in (
            None,
            valid | {"other": 1},
            valid | {"packet_id": "different"},
            valid | {"hypothesis": "  "},
            valid | {"hypothesis": "x" * 1501},
            valid | {"rules": {"change": engine.DEFAULT}},
            valid | {"rules": {name: {"penalty": 1} for name in PANELS}},
            answer(extra=1),
            answer(retain=True),
            answer(prior=math.nan),
            answer(penalty="held"),
            answer(prior="r[0]"),
            answer(retain="1 / 0"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                engine.check(PACKET, invalid)

    def test_bounds_inclusive_and_both_input_sets_required(self):
        engine.check(PACKET, answer(penalty=0.001, prior=-2, retain=0))
        engine.check(PACKET, answer(penalty=1000, prior=2, retain=2))
        for key, value in (
            ("penalty", 0.0009),
            ("penalty", 1001),
            ("prior", -2.01),
            ("prior", 2.01),
            ("retain", -0.01),
            ("retain", 2.01),
            ("penalty", "p-3"),
            ("retain", "1+2*extra"),
        ):
            with (
                self.subTest(key=key, value=value),
                self.assertRaisesRegex(ValueError, "bounds"),
            ):
                engine.check(PACKET, answer(**{key: value}))

    def test_adaptive_penalties_priors_and_post_fit_retention(self):
        panel = {"clinical": ["x", "ageattx"], "extra": ["m"], "binary": False}
        # A clinical-only refit must ignore m even when computing redundancy.
        c = [[1, -0.2, 0.7, 0.3], [-0.2, 1, 0, -0.1], [0.7, 0, 1, 0], [0.3, -0.1, 0, 1]]
        fold = {"train": c, "n": 100}
        policy = answer(
            penalty="noise + p/n + redundancy + age",
            prior="own + base - r",
            retain="1-own",
        )
        rule = engine.compile_policy(PACKET, policy)["change"]
        # Solve the two normal equations by hand, then drop the first weight.
        # Penalties 0.32, 1.32 and prior means 1, 0.4.
        second = (1.32 * (-0.1 + 1.32 * 0.4) + 0.2 * (0.3 + 0.32)) / (
            1.32 * 2.32 - 0.04
        )
        w = engine.weights(panel, fold, 0, rule, False)
        self.assertEqual([w[0], w[1], w[3]], [0, 0, 0])
        self.assertAlmostEqual(w[2], second)
        # Binary prediction has neither a matching baseline nor a base correlation.
        binary_rule = engine.compile_policy(
            PACKET, answer(retain="own + abs(base) + 1 - binary")
        )["status"]
        self.assertEqual(
            engine.fit(panel | {"binary": True}, fold, 0, binary_rule), [0, 0, 0]
        )


def direct_ridge(z, y, train, extra_prior):
    """Coordinate descent on training participants for the two test policies."""
    w = [0.0] * len(z)
    residual = list(y)
    for _ in range(100):
        movement = 0
        for j, col in enumerate(z):
            prior = extra_prior if j == 3 else 0
            gradient = fmean(col[i] * residual[i] for i in train) + 0.25 * (
                prior - w[j]
            )
            delta = gradient / (fmean(col[i] ** 2 for i in train) + 0.25)
            w[j] += delta
            movement = max(movement, abs(delta))
            for i in train:
                residual[i] -= col[i] * delta
        if movement < 1e-13:
            return w
    raise AssertionError("Synthetic ridge fit did not converge")


def row_mse(name, panel, method, include):
    """Score original-unit predictions directly, without the test moment matrix."""
    rows = people(panel)
    losses = [[] for _ in panel["targets"]]
    for train, held in builder.split(rows, name, SEED):
        x = [c + e if include else c for _, c, e, _ in rows]
        # The synthetic predictors all lie within three training SDs.
        z = []
        for col in zip(*x, strict=True):
            tr = [col[i] for i in train]
            center, spread = fmean(tr), pstdev(tr)
            z.append([(v - center) / spread for v in col])
        for j, errors in enumerate(losses):
            y = [v[j] if panel["binary"] else v[j] - c[j] for _, c, _, v in rows]
            mu = fmean(y[i] for i in train)
            scale = pstdev(y[i] for i in train)
            if method in ("persistence", "mean"):
                pred = 0 if method == "persistence" and not panel["binary"] else mu
                errors.extend((pred - y[i]) ** 2 for i in held)
                continue
            prior, retain = (0.5, 1.7) if method == "policy" else (0, 1)
            w = direct_ridge(z, [(v - mu) / scale for v in y], train, prior)
            for i in held:
                fitted = sum(coef * col[i] for coef, col in zip(w, z, strict=True))
                errors.append((mu + scale * retain * fitted - y[i]) ** 2)
    return [fmean(e) for e in losses]


class LinkedScoreTest(unittest.TestCase):
    def test_pooled_person_errors_and_equal_panel_weights(self):
        folds = {
            name: builder.aggregate(people(panel), name, SEED, panel)
            for name, panel in PANELS.items()
        }
        default = engine.compile_policy(PACKET, answer())
        self.assertEqual(engine.score(PACKET, folds, default, False)[0], 50)
        policy = engine.compile_policy(PACKET, answer(prior="0.5*extra", retain=1.7))
        for method, include in (
            ("ridge", True),
            ("policy", True),
            ("policy", False),
            ("mean", True),
            ("persistence", True),
        ):
            rules = {"ridge": default, "policy": policy}.get(
                method, dict.fromkeys(PANELS, method)
            )
            total, parts, rmse = engine.score(PACKET, folds, rules, include)
            expected = []
            for name, panel in PANELS.items():
                ref = row_mse(name, panel, "ridge", False)
                actual = row_mse(name, panel, method, include)
                moment = engine.errors(panel, folds[name], rules[name], include)
                for key, mse, pooled in zip(
                    panel["targets"], actual, moment, strict=True
                ):
                    self.assertAlmostEqual(mse, pooled, places=8)
                    self.assertAlmostEqual(math.sqrt(mse), rmse[name][key], places=7)
                points = fmean(
                    100 * b / (b + m) for b, m in zip(ref, actual, strict=True)
                )
                expected.append(round(points, 6))
                self.assertEqual(parts[name], expected[-1])
            self.assertEqual(total, round(fmean(expected), 6))
