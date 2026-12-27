"""Recheck unrounded forecasts by a different optimizer. Shared loaders and folds."""

import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import mannwhitneyu

from . import evaluate as ev
from . import specificity as sp


def second(x, y, t):
    mu = x.mean(0)
    s = x.std(0)
    s[s < 1e-10] = 1.0
    z = np.c_[np.ones(len(x)), (x - mu) / s]

    def loss(w):
        q = z @ w
        return np.mean(np.logaddexp(0, q) - y * q) + 0.025 * (w[1:] @ w[1:]), z.T @ (
            expit(q) - y
        ) / len(y) + np.r_[0, 0.05 * w[1:]]

    r = minimize(
        loss, np.zeros(z.shape[1]), method="BFGS", jac=True, options={"gtol": 1e-10}
    )
    if np.max(abs(r.jac)) > 1e-7:
        raise ValueError("Fit failure")
    return expit(r.x[0] + (t - mu) @ (r.x[1:] / s))


def verify(p, y, target):
    pos = p[y == 1]
    neg = p[y == 0]
    auc = mannwhitneyu(pos.round(10), neg.round(10)).statistic / (len(pos) * len(neg))
    np.testing.assert_allclose(
        [np.mean((p - y) ** 2), auc, np.mean(y - p)],
        [target[k] for k in ("brier", "auc", "gap")],
        atol=1e-6,
        rtol=0,
    )


def check(folder):
    r = json.loads((ev.HERE / "results.json").read_text())
    t = json.loads((ev.HERE / "specificity.json").read_text())
    a, b = ev.load(folder, False)
    for key, train, test in (("to_glioma", a, b), ("to_neuroblastoma", b, a)):
        for k, ix in (("ratio", [1]), ("atrx", [0]), ("both", [0, 1])):
            p = second(train[:, ix], train[:, 2], test[:, ix])
            verify(p, test[:, 2], r[key]["scores"][k])
        tval = np.sort(np.unique(train[:, 1]))
        splits = np.r_[-np.inf, tval[:-1] + np.diff(tval) / 2, np.inf]
        val = min(
            splits, key=lambda u: np.count_nonzero((train[:, 1] > u) != train[:, 2])
        )
        verify(
            (test[:, 1] > val).astype(float), test[:, 2], r[key]["scores"]["learned"]
        )
    with closing(load_workbook(folder / ev.FILE, read_only=True, data_only=True)) as w:
        rows = [
            v
            for v in w.active.iter_rows(min_row=2, values_only=True)
            if v[4] in ("POS", "NEG")
        ]
    f = sp.split(len(b), 809)
    x = sp.clinical(rows)
    for k, z in (("control", x), ("plus", np.c_[x, b[:, 1]]), ("ratio", b[:, 1:2])):
        p = np.empty(len(b))
        for i in range(5):
            p[f == i] = second(z[f != i], b[f != i, 2], z[f == i])
        verify(p, b[:, 2], t["internal"]["scores"][k])
    idx = [i for i, v in enumerate(rows) if v[2] in ("POSITIVE", "NEGATIVE")]
    y = np.array([rows[i][2] == "POSITIVE" for i in idx], float)
    for k, ix in (("ratio", [1]), ("both", [0, 1])):
        p = second(a[:, ix], a[:, 2], b[idx][:, ix])
        verify(p, y, t["microscopy"]["scores"][k])
        if np.sum((p >= 0.5) != y) != t["microscopy"]["disagreements"][k]:
            raise ValueError("Microscopy mismatch")
    print("External, internal and microscopy point checks agree.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
