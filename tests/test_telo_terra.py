"""No study records needed for these structural tests."""

import unittest

import numpy as np

from biotwinbench.simulators.telomere_junctions import features, prepare, project
from biotwinbench.simulators.telomere_terra import center, fit, weights
from studies.telomere.terra.evaluate import take
from studies.telomere.terra.reserve import NAMES, report


class Readouts(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(735)
        self.d = {
            "core": r.normal(size=(170, 10)),
            "g": np.repeat(["a", "b", "c", "d"], [40, 80, 15, 35]),
            "signatures": r.normal(size=(170, 39)),
            "dna": r.normal(size=(170, 2)),
            "variant": r.normal(size=(170, 9)),
            "events": r.binomial(2, 0.25, 170),
            "side": np.repeat([0, 1], 85),
            "rna": r.normal(size=170),
        }
        self.a = take(self.d, slice(120))
        self.b = take(self.d, slice(120, None))

    def test_equal_groups(self):
        w = weights(self.d["g"])
        for k in "abcd":
            self.assertAlmostEqual(w[self.d["g"] == k].sum(), 0.25)

    def test_group_location(self):
        x = self.d["rna"]
        g = self.d["g"]
        np.testing.assert_allclose(
            center(x, g), center(x + 4 * (g == "d"), g), atol=1e-13
        )

    def test_rna_predictions_without_targets(self):
        a = self.a
        b = self.b
        a = {**a, "core": np.column_stack([a["core"], a["events"]])}
        b = {**b, "core": np.column_stack([b["core"], b["events"]])}
        for key in ["both", "context", "two", "ratio", "richDNA"]:
            m = fit(a, a["rna"], key)
            z = m.predict({k: v for k, v in b.items() if k != "rna"})
            np.testing.assert_allclose(z, m.predict(b))
            self.assertAlmostEqual(z[:15].mean(), 0)

    def test_no_hidden_event_input(self):
        models = NAMES + ["offsetFull", "flexFull"]
        v = project(self.a, self.b, models)
        altered = {k: x for k, x in self.b.items() if k not in ("events", "rna")}
        for k, z in project(self.a, altered, models).items():
            np.testing.assert_array_equal(z, v[k])
            self.assertTrue(np.all((z >= 0) & (z <= 1)))

    def test_no_tainted_core(self):
        bad = {**self.b, "core": np.column_stack([self.b["core"], self.b["events"]])}
        with self.assertRaises(ValueError):
            prepare(self.a, bad)

    def test_no_destination_fit(self):
        tiny = take(self.b, slice(2))
        for mode in ["leanFull", "offsetFull", "baseFull"]:
            v = project(self.a, tiny, [mode])[mode]
            np.testing.assert_allclose(v, project(self.a, self.b, [mode])[mode][:2])

    def test_input_separation(self):
        x, y = prepare(self.a, self.b)
        z = y.copy()
        z[:, 49:] += 32
        for kind in ["lean", "base", "breaks", "flex", "offset"]:
            np.testing.assert_array_equal(features(y, kind), features(z, kind))
        self.assertEqual(
            features(x, "leanFull").shape[1] - features(x, "lean").shape[1], 11
        )

    def test_missing(self):
        self.a["variant"][0, 3] = np.nan
        self.b["variant"][0, 3] = np.nan
        x, y = prepare(self.a, self.b)
        self.assertEqual(x[0, 54], y[0, 54])

    def test_stratum_balance(self):
        d = {"events": np.array([1, 0, 0]), "side": np.array([0, 1, 1])}
        estimates = {k: np.zeros(3) for k in [*NAMES, "tree", "treeFull"]}
        self.assertAlmostEqual(report(d, estimates)["mse"]["lean"], 0.5)


class SecondCalls(unittest.TestCase):
    def test_auc_eligibility(self):
        from studies.telomere.terra.second import auc

        y = np.array([0, 0, 0, 1, 1, 1], bool)
        self.assertIsNone(auc(y[:-1], y[:-1]))
        self.assertAlmostEqual(auc(y, y), 1.0)
        self.assertAlmostEqual(auc(y, ~y), 0.0)
        self.assertAlmostEqual(auc(y, np.ones(6)), 0.5)

    def test_related_projects(self):
        from studies.telomere.terra.families import labels

        d = {
            "g": np.array(
                ["PACA-AU", "PAEN-IT", "SARC-US", "BOCA-UK", "KIRC-US", "RECA-EU"]
            )
        }
        self.assertEqual(
            list(labels(d)),
            ["pancreas", "pancreas", "soft tissue", "bone", "kidney", "kidney"],
        )


class Lines(unittest.TestCase):
    def test_clipping_and_imputation_on_training_only(self):
        from studies.telomere.terra.lines import scale

        x = np.random.default_rng(1).normal(size=(50, 12))
        x[1, 0] = np.nan
        a, b = scale(x[:35], x[35:])
        x[-1] = 1e6
        c, d = scale(x[:35], x[35:])
        np.testing.assert_array_equal(a, c)
        np.testing.assert_allclose(b[:-1], d[:-1])
        self.assertTrue(np.isfinite(a).all())
        self.assertAlmostEqual(a[:, 0].max(), d[-1, 0])

    def test_test_labels_never_used(self):
        from studies.telomere.terra.lines import folds

        rng = np.random.default_rng(652)
        x = rng.normal(size=(90, 12))
        y = rng.random((90, 2)) > 0.4
        g = np.repeat([0, 1, 2], 30)
        p, _ = folds(x, y, g, "0.1", False)
        y[g == 1] = ~y[g == 1]
        q, _ = folds(x, y, g, "0.1", False)
        np.testing.assert_array_equal(p[g == 1], q[g == 1])

    def test_telomere_separation(self):
        from studies.telomere.terra.lines import folds

        rng = np.random.default_rng(77)
        x = rng.normal(size=(90, 12))
        y = rng.random((90, 2)) > 0.4
        g = np.repeat([0, 1, 2], 30)
        p, _ = folds(x, y, g, "0.1", False)
        x[:, -1] = rng.normal(size=len(x))
        q, _ = folds(x, y, g, "0.1", False)
        np.testing.assert_allclose(p[:, :, 0], q[:, :, 0])
        self.assertGreater(np.max(abs(p[:, :, 1] - q[:, :, 1])), 0.001)

    def test_pairwise_and_ranking_agree(self):
        from studies.telomere.terra.line_audit import auc
        from studies.telomere.terra.lines import contrast

        rng = np.random.default_rng(32)
        y = rng.random((50, 2)) > 0.4
        p = rng.integers(0, 5, (50, 2, 2))
        np.testing.assert_allclose(
            contrast(y, p),
            [auc(y[:, j], p[:, j, 1]) - auc(y[:, j], p[:, j, 0]) for j in range(2)],
        )


class ExternalLung(unittest.TestCase):
    def test_background_and_ratio_are_isolated(self):
        from studies.telomere.terra.lung import train, transform

        rng = np.random.default_rng(992)
        x = rng.normal(size=(160, 10))
        a = transform(x)
        x[:, 7:9] = rng.normal(size=(160, 2))
        b = transform(x)
        y = rng.random((160, 2)) < 0.3
        w = np.full(160, 1 / 160)
        np.testing.assert_array_equal(train(a, y, w)[:, 0], train(b, y, w)[:, 0])
        np.testing.assert_array_equal(train(a, y, w, True), train(b, y, w, True))
        self.assertTrue(np.all(train(a, y, w)[:, :, 11] == 0))

    def test_rank_scaling(self):
        from studies.telomere.terra.lung import transform

        x = np.arange(70, dtype=float).reshape(7, 10)
        x[2, 0] = np.nan
        z = transform(x)
        self.assertEqual(z[2, 1], 0)
        np.testing.assert_allclose(z[:, 8], z[:, 7] ** 2)
        x[:, 7] = np.exp(x[:, 7])
        np.testing.assert_allclose(z, transform(x))

    def test_logit_solution(self):
        from studies.telomere.terra.lines import logistic
        from studies.telomere.terra.lung import predict, train, transform

        rng = np.random.default_rng(638)
        x = transform(rng.normal(size=(200, 10)))
        y = rng.random((200, 2)) < 0.25
        w = rng.random(200)
        w /= w.sum()
        p = predict(x, train(x, y, w))
        for i in range(2):
            for j, n in enumerate([9, 11]):
                q = logistic(
                    alpha=0.05, solver="newton-cholesky", tol=1e-10
                ).fit(x[:, 1:n], y[:, i], sample_weight=w)
                np.testing.assert_allclose(
                    q.predict_proba(x[:, 1:n])[:, 1], p[:, i, j], atol=1e-7
                )

    def test_resume_and_verify(self):
        from hashlib import sha256
        from io import BytesIO
        from unittest.mock import patch

        from studies.telomere.terra.lung import download_checked

        a = BytesIO(b"abc")
        a.status = 200
        a.headers = {"Accept-Ranges": "bytes"}
        b = BytesIO(b"def")
        b.status = 206
        b.headers = {"Content-Range": "bytes 3-5/6"}
        with (
            patch("studies.telomere.terra.lung.urlopen", side_effect=[a, b]) as f,
            patch("studies.telomere.terra.lung.time.sleep"),
        ):
            self.assertEqual(
                download_checked("https://example.org", sha256(b"abcdef").hexdigest()),
                b"abcdef",
            )
            self.assertEqual(f.call_args.args[0].get_header("Range"), "bytes=3-")
