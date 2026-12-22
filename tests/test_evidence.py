"""Independent checks of the public observation-to-answer contracts."""

import copy
import itertools
import json
import math
import re
import unittest
from statistics import linear_regression, mean

from biotwinbench.discovery import evidence


def _solve(a, b):
    """Pivoted elimination on an augmented matrix (tests only)."""
    rows = [list(row) + [v] for row, v in zip(a, b)]
    for i in range(len(rows)):
        k = max(range(i, len(rows)), key=lambda j: abs(rows[j][i]))
        rows[i], rows[k] = rows[k], rows[i]
        pivot = rows[i][i]
        rows[i] = [x / pivot for x in rows[i]]
        for j in range(len(rows)):
            if i != j:
                rows[j] = [v - rows[j][i] * w for v, w in zip(rows[j], rows[i])]
    return [row[-1] for row in rows]


def _frame_features(row, feature, terms):
    # Independently segment by merging 4-adjacent sets (the engine uses flood fill).
    scar, cutoff, month, polarity, burden = map(int, re.findall(r"[-+]?\d+", row["note"]))
    mask = {
        (i, j)
        for i, line in enumerate(row["frame"])
        for j, digit in enumerate(line)
        if i != scar and int(digit) >= cutoff
    }
    groups = []
    for i, j in sorted(mask):
        part = {(i, j)}
        for old in groups[:]:
            if (i - 1, j) in old or (i, j - 1) in old:
                part |= old
                groups.remove(old)
        groups.append(part)
    sizes = [len(g) for g in groups]
    columns = {j for i, j in mask}
    border = sum(len(g) for g in groups if any(i in (0, 11) or j in (0, 11) for i, j in g))
    adjacencies = sum(((i + 1, j) in mask) + ((i, j + 1) in mask) for i, j in mask)
    value = [
        len(groups),
        len(mask),
        max(sizes, default=0),
        sizes.count(1),
        sum(s >= 3 for s in sizes),
        4 * len(mask) - 2 * adjacencies,
        len({i for i, j in mask}),
        sum(s * s for s in sizes),
        border,
        max(columns) - min(columns) + 1 if mask else 0,
    ][feature]
    x, y = zip(*[(t, v) for t, v in zip(row["months"], row["readings"]) if v is not None and t != month])
    slope = polarity * linear_regression(x, y).slope
    features = {
        "1": 1,
        "image": value,
        "slope": slope,
        "burden": burden,
        "image*slope": value * slope,
        "burden*slope": burden * slope,
    }
    return [features[k] for k in terms]


class EvidenceTests(unittest.TestCase):
    def test_round_trip_and_negative_controls(self):
        for suite in evidence.SUITES:
            for index in range(30):
                with self.subTest(suite=suite, index=index):
                    pub, key = evidence.make(suite, index, 481)
                    first = json.dumps([pub, key], allow_nan=False)
                    self.assertEqual(first, json.dumps(evidence.make(suite, index, 481)))
                    self.assertNotEqual(pub, evidence.make(suite, index, 482)[0])
                    self.assertTrue({"seed", "reference", "baseline", "gold"}.isdisjoint(pub))
                    pub, key = json.loads(first)
                    metrics = evidence.evaluate(pub, key, key["reference"])
                    self.assertEqual(set(metrics.values()), {1.0})
                    base = evidence.evaluate(pub, key, key["baseline"])
                    self.assertEqual(set(metrics), set(base))
                    self.assertLess(mean(base.values()), 0.8)
                    self.assertEqual(first, json.dumps([pub, key]))

    def test_bad_answers_fail_closed(self):
        examples = {
            "causal": ("crude", [True, "0", 10**400, None, math.nan, math.inf]),
            "replication": ("p", [False, -1, 1.01, math.nan, []]),
            "unknowns": ("year20", [[False], [1.0], [11, 11], "undecided", None]),
            "multimodal": ("image", [True, -1, 1.5, math.inf, "1"]),
        }
        for suite, (field, invalid) in examples.items():
            pub, key = evidence.make(suite, 12, 8)
            for malformed in [
                None,
                {},
                {"results": "bad"},
                {"results": []},
                {"results": key["reference"]["results"][:-1]},
            ]:
                with self.assertRaises(ValueError):
                    evidence.evaluate(pub, key, malformed)
            altered = copy.deepcopy(key["reference"])
            for x in invalid:
                altered["results"][0][field] = x
                with self.assertRaises(ValueError):
                    evidence.evaluate(pub, key, altered)
            del altered["results"][0][field]
            with self.assertRaises(ValueError):
                evidence.evaluate(pub, key, altered)
        for bad_index in (True, -1, 30, 4.5):
            with self.assertRaises(ValueError):
                evidence.make("unknowns", bad_index, 3)

    def test_minimal_adjustment_and_total_effect(self):
        def adjust(arcs, latent=""):
            return evidence._adjustment(arcs.split(), latent, "x", "y")

        self.assertEqual(adjust("xy ax by as bs xm my"), [])
        self.assertEqual(adjust("xy ax ab by xs ys"), ["a"])
        self.assertEqual(adjust("xy ax ab by xs ys", "a"), ["b"])
        self.assertIsNone(adjust("xy ax ay ab", "a"))
        self.assertEqual(adjust("xy ax ay bx by xm my"), ["a", "b"])
        sizes = set()
        for i in range(30):
            pub, key = evidence.make("causal", i, 9001)
            for case, row in zip(pub["cases"], key["reference"]["results"]):
                x, y, cov = case["exposure"], case["outcome"], case["observed_covariance"]
                self.assertAlmostEqual(row["crude"], cov[x][y] / cov[x][x])
                if row["adjust"] is None:
                    self.assertIsNone(row["effect"])
                    continue
                regressors = [x] + row["adjust"]
                sizes.add(len(regressors))
                beta = _solve(
                    [[cov[a][b] for b in regressors] for a in regressors], [cov[a][y] for a in regressors]
                )
                self.assertAlmostEqual(row["effect"], beta[0])
        self.assertGreaterEqual(len(sizes), 4)

    def test_replicate_from_raw_rows(self):
        # Independently reproduce paired endpoint differences in both cohorts.
        pub, key = evidence.make("replication", 20, 711)
        record = key["reference"]["results"][0]
        for cohort, estimate, pfield in (("study", "estimate", "p"), ("independent", "repeat", "repeat_p")):
            by_site = {}
            for site, qc, a, b, *_ in pub["cases"][0][cohort]:
                if qc:
                    by_site.setdefault(site, []).append(b - a)
            values = list(map(mean, by_site.values()))
            self.assertAlmostEqual(record[estimate], mean(values))
            null = [0.0]
            for value in values:
                null = [x + d for x in null for d in (value, -value)]
            self.assertEqual(
                record[pfield], sum(abs(x) >= abs(sum(values)) - 1e-10 for x in null) / len(null)
            )
        self.assertEqual(
            record["replicates"],
            record["estimate"] * record["repeat"] > 0 and max(record["p"], record["repeat_p"]) <= 0.05,
        )

    def test_minimum_cost_measures_and_ambiguity(self):
        models = {
            "A": {"year20": 1, "signals": {"x": 0, "y": 0, "z": 4}},
            "B": {"year20": 2, "signals": {"x": 2, "y": 3, "z": 0}},
        }
        probes = {k: {"cost": 1, "error": 1} for k in "xyz"}
        self.assertEqual(evidence._plan(models, probes), ("measurable", ["y"]))
        self.assertEqual(evidence._plan(models, {"x": probes["x"]}), ("ambiguous", None))
        statuses = set()
        for index in range(30):
            pub, key = evidence.make("unknowns", index, 537)
            for task, result in zip(pub["cases"], key["reference"]["results"]):
                statuses.add(result["status"])
                models = {
                    k: v
                    for k, v in task["models"].items()
                    if sum(a is not None and abs(a - b) > 1 for a, b in zip(task["observed"], v["history"]))
                    <= task["max_outliers"]
                }
                self.assertEqual(result["models"], sorted(models))
                self.assertEqual(result["year20"], sorted({m["year20"] for m in models.values()}))
                if len(result["year20"]) <= 1:
                    self.assertEqual(result["status"], "resolved" if models else "contradiction")
                    continue
                probes = task["probes"]
                pairs = [
                    (a, b)
                    for a, b in itertools.combinations(models.values(), 2)
                    if a["year20"] != b["year20"]
                ]
                best = None
                for mask in range(2 ** len(probes)):
                    selected = [key for j, key in enumerate(sorted(probes)) if mask >> j & 1]
                    if all(
                        any(
                            abs(a["signals"][k] - b["signals"][k]) > 2 * probes[k]["error"]
                            for k in selected
                        )
                        for a, b in pairs
                    ):
                        rank = (sum(probes[k]["cost"] for k in selected), len(selected), selected)
                        best = rank if best is None else min(best, rank)
                self.assertEqual(result["measure"], best[-1] if best else None)
        self.assertEqual(statuses, {"resolved", "contradiction", "ambiguous", "measurable"})

    def test_public_multimodal_identifiability(self):
        for index in range(30):
            pub, key = evidence.make("multimodal", index, 134)

            def vector(row, feature=index % 10, terms=pub["terms"]):
                return _frame_features(row, feature, terms)

            cols = list(zip(*[vector(row) for row in pub["training"]]))
            labels = [row["year20"] for row in pub["training"]]

            def dot(x, y):
                return math.fsum(a * b for a, b in zip(x, y))

            fitted = _solve([[dot(u, v) for v in cols] for u in cols], [dot(u, labels) for u in cols])
            for case, ref in zip(pub["cases"], key["reference"]["results"]):
                vec = vector(case)
                self.assertEqual(vec[1], ref["image"])
                self.assertAlmostEqual(vec[2], ref["slope"])
                self.assertAlmostEqual(dot(vec, fitted), ref["year20"], places=6)


if __name__ == "__main__":
    unittest.main()
