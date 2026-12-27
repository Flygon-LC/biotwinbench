import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_polarity as m
from studies.telomere.polarity import replay
from studies.telomere.polarity import sources as s


def fixture():
    rng = np.random.default_rng(22)
    arr = rng.normal(size=(48, 11))
    arr[:, 0] = np.repeat(np.arange(1, 13), 4)
    arr[:, 1] = rng.uniform(0.01, 0.5, 48)
    arr[:, 2:4] = rng.choice([0, 1], (48, 2))
    arr[:, 6::2] = rng.uniform(0.1, 0.6, (48, 3))
    return arr


class Tests(unittest.TestCase):
    def test_duplicate(self):
        row = ["id", 1, 222, "A", 0.4, 0, 0, 0.5, 1.0, 0.2, 0.0, 0.5, 0.3, 0.1]
        self.assertEqual(m.panel([row])[0, 4], 0.5)
        with self.assertRaises(ValueError):
            m.panel([row, ["other", *row[1:]]])
        with self.assertRaises(ValueError):
            m.panel([[*row[:-1], 0]])
        with self.assertRaises(ValueError):
            m.panel([[*row[:-1], float("nan")]])

    def test_no_target_leak(self):
        a = fixture()
        for j, k in enumerate(m.OUTCOMES):
            b = a.copy()
            b[:4, 5 + 2 * j : 7 + 2 * j] *= 50
            p, q = [m.forecast(x, k) for x in (a, b)]
            for name in p:
                np.testing.assert_allclose(p[name][:4], q[name][:4])

    def test_freeze(self):
        a = fixture()
        b = a.copy()
        b[:, 5:7] *= 9
        p, q = [m.forecast(a, "adeno", x) for x in (a, b)]
        for name in p:
            np.testing.assert_allclose(p[name], q[name])

    def test_target_order(self):
        a = fixture()
        a[:, 5] = 3 * a[:, 4] + a[:, 7] + 5 * a[:, 9]
        np.testing.assert_allclose(m.forecast(a, "adeno")["combined"], a[:, 5])

    def test_refit(self):
        a = fixture()
        y, se, d = m.design(a, "adeno")
        X = d["lung"]
        tr = a[:, 0] != 1
        w = (se[tr] ** -2)[:, None]
        coeffs = np.linalg.solve(X[tr].T @ (w * X[tr]), X[tr].T @ (w[:, 0] * y[tr]))
        np.testing.assert_allclose(X[~tr] @ coeffs, m.forecast(a, "adeno")["lung"][~tr])

    def test_sign_randomization(self):
        a = fixture()
        v, p = m.randomized(a)
        fit = m.score(a, details=False)
        self.assertAlmostEqual(fit["adeno"]["combined"], v)
        self.assertTrue(1 / 5000 <= p <= 1)

    def test_cluster(self):
        v = m.block_score(
            np.array([2.0, 3.0, 4.0]),
            np.array([1, 2, 2]),
            np.array([[0, 0], [0, 1], [1, 1]]),
        )
        np.testing.assert_array_equal(v, [29, 25, 4, 8, 29, 50])

    def test_reversed_alleles(self):
        r = ["test", 1, 123, "A", "C", "G", None, None, 0.12, None, 1, 1]
        self.assertAlmostEqual(
            s.align(r, [[1, 123, "C", "G", 0.3, 0.4, 0.88]])[0], -0.3
        )
        self.assertIsInstance(s.align(r, [[1, 123, "G", "C", 0.3, 0.4, 0.88]]), str)
        self.assertIsInstance(s.align(r, [[1, 123, "A", "C", 0.3, 0.4, 0.12]]), str)

    def test_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.gz"
            path.write_bytes(gzip.compress(b"wrong header\n"))
            with self.assertRaises(ValueError):
                s.extract(path)

    def test_plan(self):
        s.checked(s.ROOT / "PLAN.md", s.PLAN)
        self.assertEqual([len(p) for p in s.panels()], [183, 119, 250])

    def test_archive(self):
        def read(k):
            return json.loads((s.ROOT / f"{k}.json").read_text())

        records = s.merge(read("cancer"))
        self.assertEqual(records, read("matched"))
        self.assertEqual(replay.evaluate(records), read("results"))

    def test_ridge_scaling(self):
        a = fixture()
        y, se, d = m.design(a, "adeno")
        X = d["background"]
        weights = se**-2
        reg = np.diag(np.mean(X**2, axis=0) * np.sum(weights) * 0.1)
        reg[0, 0] = 0
        estimate = np.linalg.solve((X.T * weights) @ X + reg, X.T @ (weights * y))
        np.testing.assert_allclose(m.fit(X, y, se, True), estimate)

    def test_archive_independent(self):
        from studies.telomere.polarity import audit

        def read(k):
            return json.loads((s.ROOT / f"{k}.json").read_text())

        matched = read("matched")
        results = read("results")
        self.assertEqual(audit.run(matched, results), read("audit"))
        results["fresh"]["adeno"]["combined"]["gain"] += 1
        with self.assertRaises(ValueError):
            audit.run(matched, results)

    def test_reject_intersection(self):
        data = json.loads((s.ROOT / "matched.json").read_text())
        data["screen"] = data["initial"]
        with self.assertRaises(ValueError):
            replay.evaluate(data)

    def test_original_signs(self):
        from studies.telomere.polarity.orientation import verify

        r = next(row for row in s.panels()[0] if len(row[4]) == len(row[5]) == 1)
        prefix = [f"{r[1]}_{r[2]}_{r[4]}_{r[5]}", r[3], str(r[1]), str(r[2]), *r[4:6]]
        archive = {row[3]: "excluded" for panel in s.panels() for row in panel}
        archive[r[3]] = [0.03, 0.02, 0.4]
        header = ["-"] * 19 + [
            "beta",
            "standard_error",
            "effect_allele",
            "other_allele",
            "effect_allele_frequency",
        ]
        fields = prefix + ["-"] * 13 + ["-0.03", "0.02", r[4], r[5], "0.6"]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "test.gz"
            file.write_bytes(
                gzip.compress(
                    ("\t".join(header) + "\n" + "\t".join(fields) + "\n").encode()
                )
            )
            self.assertEqual(verify(file, archive), {"reversed": 1})
            archive[r[3]][0] *= -1
            with self.assertRaises(ValueError):
                verify(file, archive)

    def test_external_predictions(self):
        from studies.telomere.polarity import taiwan

        def read(k):
            return json.loads((s.ROOT / f"{k}.json").read_text())

        d = read("matched")
        tw = read("taiwan")
        results = taiwan.run(d, tw)
        self.assertEqual(results, read("external"))
        coefs = read("results")["initial"]["adeno"]["frozen"]["combined"]
        for k in ["fresh", "screen"]:
            err = []
            for r in d[k]["data"]:
                if r[0] not in tw or r[6]:
                    continue
                y, se = tw[r[0]]
                e = coefs[0] * r[10] + coefs[1] * r[12] + coefs[2] * r[7] - y
                err.append((e / se) ** 2)
            self.assertEqual(len(err), results[k]["n"])
            self.assertAlmostEqual(
                np.mean(err), results[k]["mse"]["combined"], places=5
            )

    def test_attenuation_frozen(self):
        from studies.telomere.polarity import diagnostic

        def read(k):
            return json.loads((s.ROOT / f"{k}.json").read_text())

        data = read("matched")
        before = diagnostic.recalibrate(data, read("taiwan"))
        self.assertEqual(before, read("calibration"))
        for r in data["screen"]["data"]:
            r[8] *= -4
        after = diagnostic.recalibrate(data, read("taiwan"))
        self.assertEqual(before["factors"], after["factors"])
        self.assertEqual(before["taiwan"], after["taiwan"])
        self.assertNotEqual(before["europe"], after["europe"])

    def test_exploration_separate(self):
        from studies.telomere.polarity import diagnostic

        def read(k):
            return json.loads((s.ROOT / f"{k}.json").read_text())

        data = read("matched")
        self.assertEqual(diagnostic.run(data), read("diagnostic"))
        r = read("results")
        self.assertFalse(all(r["criteria"].values()))
        for k in ["fresh", "screen"]:
            self.assertGreater(r[k]["adeno"]["combined"]["gain"], 0)
            self.assertLess(r[k]["adeno"]["joint_zero"]["gain"], 0)
