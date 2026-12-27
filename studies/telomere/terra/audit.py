"""Cross-check central losses via separate feature layouts and solvers."""

import json
import sys
from pathlib import Path

import numpy as np

from .lines import logistic
from .sources import load

HERE = Path(__file__).parent


def weight(g):
    return np.array([1 / (g == v).sum() for v in g]) / len(set(g))


def demean(x, g):
    result = x.copy()
    for k in set(g):
        result[g == k] -= np.mean(x[g == k], axis=0)
    return result


def verify(v, expect):
    if not np.isclose(v, expect, atol=7e-8, rtol=0):
        raise AssertionError((v, expect))


def check_rna(d):
    saved = json.loads((HERE / "results.json").read_text())
    for left, right, name in [
        (0, 1, "A to B"),
        (1, 0, "B to A"),
        (None, 2, "US to Europe"),
    ]:
        i = d["side"] == left if left is not None else d["side"] < 2
        j = d["side"] == right
        w = weight(d["g"][i])
        t = weight(d["g"][j])
        y = demean(d["rna"], d["g"])
        for k in ["context", "both", "two", "ratio"]:
            x = np.column_stack((d["core"], d["signatures"], d["dna"]))
            x[np.isnan(x[:, 0]), 0] = np.nanmean(x[i, 0])
            if k == "context":
                x = x[:, :-2]
            if k == "two":
                x = x[:, -2:]
            if k == "ratio":
                x = x[:, [-2]] - x[:, [-1]]
            x = demean(x, d["g"])
            sd = np.sqrt(np.average(x[i] ** 2, axis=0, weights=w))
            sd[sd < 1e-9] = 1
            x = x / sd
            a = np.vstack(
                (np.sqrt(w[:, None]) * x[i], np.sqrt(0.1) * np.eye(x.shape[1]))
            )
            b = np.r_[np.sqrt(w) * y[i], np.zeros(x.shape[1])]
            v = np.linalg.lstsq(a, b, rcond=None)[0]
            verify(t @ ((y[j] - x[j] @ v) ** 2), saved[name]["mse"][k])


def check_dna(s, t, reserve=False):
    saved = json.loads(
        (HERE / ("reserve.json" if reserve else "insertions.json")).read_text()
    )
    if reserve:
        saved = saved["all"]

    def raw(d):
        return np.column_stack((d["core"], d["signatures"], d["dna"], d["variant"]))

    a, b = raw(s), raw(t)
    for j in range(a.shape[1]):
        median = np.nanmedian(a[:, j])
        for mat in [a, b]:
            mat[np.isnan(mat[:, j]), j] = median
        if j not in [1, 2, 5, 8, 9]:
            bounds = np.quantile(a[:, j], [0.01, 0.99])
            for mat in [a, b]:
                mat[:, j] = np.clip(mat[:, j], *bounds)
    w = weight(s["g"])
    dest = weight(t["side" if reserve else "g"])
    for key in [
        "lean",
        "leanDNA",
        "leanFull",
        "base",
        "baseFull",
        "breaks",
        "breaksFull",
    ]:

        def layout(m, key=key):
            cols = [m[:, 7], m[:, 7] ** 2]
            if not key.startswith("breaks"):
                cols.extend(np.delete(m[:, :10], 7, axis=1).T)
            if key.startswith("base"):
                cols.extend(m[:, 10:49].T)
            if key.endswith("Full"):
                cols.extend(m[:, 49:].T)
            elif key.endswith("DNA"):
                cols.extend(m[:, 49:51].T)
            return np.array(cols).T

        x, z = layout(a), layout(b)
        mean = np.average(x, axis=0, weights=w)
        sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
        sd[sd < 1e-8] = 1
        model = logistic(alpha=0.01, solver="newton-cholesky", tol=1e-11)
        model.fit((x - mean) / sd, s["events"] > 0, sample_weight=w)
        probs = model.predict_proba((z - mean) / sd)[:, 1]
        verify(dest @ ((probs - (t["events"] > 0)) ** 2), saved["mse"][key])


def main(folder):
    check_rna(load(folder))
    d = load(folder, junctions=True)
    check_dna(
        *[{k: v[i] for k, v in d.items()} for i in [d["side"] == 0, d["side"] != 0]]
    )
    check_dna(d, load(folder, junctions=True, reserve=True), True)
    print("Matched 26 central loss estimates with separate solvers.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
