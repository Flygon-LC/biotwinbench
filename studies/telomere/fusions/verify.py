"""Check the C-circle fits and peer results without the replay estimators."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from studies.telomere.fusions.source import extend, read


def verify(cache):
    _, pan, cca, _ = read(cache)
    tab = extend(cache)
    expected = json.loads(Path(__file__).with_name("results.json").read_bytes())

    def check(actual, goal):
        np.testing.assert_allclose(actual, goal, atol=1.1e-6, rtol=0)

    def mutations(t):
        return [
            t[22] == "ATRX_DAXX_trunc",
            t[22] == "ATRX_DAXX_non_trunc",
            int(t[21] is not None),
        ]

    a = []
    for t, r, y in cca:
        distances = [v if isinstance(v, (int, float)) else np.nan for v in r[18:27]]
        a.append(
            [
                t[18],
                t[2],
                t[14],
                np.log(t[1]),
                t[3],
                *mutations(t),
                *distances,
                *np.log1p(r[13:15]),
                *np.log1p(np.multiply(100, t[5:7])),
            ]
        )
    h = np.array([t[11] for t, r, y in cca])
    labels = np.array([y for t, r, y in cca])
    for k in set(h):
        i = h != k
        for model, n in [("content", 8), ("strong", 19), ("full", 21)]:
            x = np.array(a)[:, :n]
            m = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(solver="newton-cg", tol=1e-12, max_iter=100),
            )
            p = m.fit(x[i], labels[i]).predict_proba(x[~i])[:, 1]
            old = expected["assay"][k]["models"][model]
            check(roc_auc_score(labels[~i], p), old["auc"])
            check(np.mean((labels[~i] - p) ** 2), old["brier"])
    d = pan["blood"]
    x, z, y, groups, side = [], [], [], [], []
    types = sorted({t[11] for t, b in d})
    for t, b in d:
        project, row = tab[t[8]]
        groups.append((project, t[11]))
        side.append(project.endswith("-US"))
        x.append(
            [
                t[2],
                t[14],
                np.log(t[1]),
                t[3],
                *mutations(t),
                t[15] if isinstance(t[15], (float, int)) else np.nan,
                t[13] == "male",
                t[17],
                t[20],
                row[9],
                *[k == t[11] for k in types],
            ]
        )
        z.append(np.log1p(np.multiply(t[5:8], 100)))
        y.append(np.log1p(100 * b[7]))
    y = np.asarray(y)
    for sign, key in [(True, "US"), (False, "other")]:
        test = np.array(side) == sign
        same = np.array([g for g, u in zip(groups, test, strict=True) if u])
        # Independent dense leave-self-out averaging matrix
        matrix = (same[:, None, :] == same[None, :, :]).all(axis=2)
        np.fill_diagonal(matrix, False)
        counts = matrix.sum(1)
        ok = counts >= 9
        for name in ["tree", "ridge"]:
            answers = []
            for features in (np.array(x), np.column_stack((x, z))):
                learner = (
                    ExtraTreesRegressor(
                        n_estimators=100,
                        random_state=4402,
                        max_features=0.8,
                        min_samples_leaf=10,
                        n_jobs=1,
                    )
                    if name == "tree"
                    else make_pipeline(StandardScaler(), Ridge(alpha=1, solver="svd"))
                )
                pred = (
                    make_pipeline(SimpleImputer(strategy="median"), learner)
                    .fit(features[~test], y[~test])
                    .predict(features[test])
                )
                answers.append(pred)
            base, added = answers
            peer = base[ok] + matrix[ok] @ (added - base) / counts[ok]
            errors = [
                np.mean((y[test][ok] - p) ** 2) for p in (base[ok], added[ok], peer)
            ]
            check(errors, expected["peers"][key][name]["mse"][:3])
            check(
                [np.mean((y[test] - p) ** 2) for p in answers],
                expected["origins"][key][name]["mse"][1:],
            )
    print("Separate fits verified the assay, tumor-only and peer comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    verify(parser.parse_args().cache)
