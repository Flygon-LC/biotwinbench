"""Second implementation of the point estimates using the same source and cohort loaders."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

from biotwinbench.simulators import telomere_progression as sim

from . import assay, bridge, evaluate, followup, sources


def verify(value, expected):
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-6)


def enzyme(panels):
    rows = []
    for a in panels:
        z = (rankdata(a, axis=0) - 0.5) / len(a) - 0.5
        rows.append(z / np.sqrt(len(a) * len(panels)))
    m = np.vstack(rows)
    return nnls(np.vstack([m[:, :2], 0.1 * np.eye(2)]), np.r_[m[:, 2], 0.0, 0.0])[0]


def designs(a, c, train, weights, time):
    stage = np.column_stack([a[:, 0] == i for i in range(1, 5)])
    x = np.c_[a[:, 1:4], a[:, 1] ** 2, stage]
    if not time:
        for k in np.unique(c):
            x = np.c_[x, c == k, stage * (c == k)[:, None]]
    r = np.zeros_like(a[:, 4:], dtype=float)
    for k in np.unique(c):
        m = c == k
        u = a[train[c[train] == k], 4:]
        v = a[m, 4:]
        r[m] = (
            (u[:, None, :] < v).mean(axis=0)
            + 0.5 * (u[:, None, :] == v).mean(axis=0)
            - 0.5
        )
    base = np.c_[x, r[:, :6], r[:, 0, None] * r[:, 3:6]]
    h = r[:, 3:6].mean(axis=1, keepdims=True)
    b = r[:, [7, 6]] @ weights
    return {
        "clinical": x,
        "control": base,
        "linked": np.c_[base, r[:, 6:], h * r[:, 6:]],
        "activity": np.c_[base, b],
        "activity_damage": np.c_[base, b, h[:, 0] * b],
        "clinical_activity": np.c_[x, b],
    }


def sets(rows, data):
    _, c, _, entry, end, event = data
    for i in rows:
        if event[i] and end[i] <= 1095:
            at = rows[
                (c[rows] == c[i]) & (entry[rows] < end[i]) & (end[rows] >= end[i])
            ]
            if len(at) > 1:
                yield i, at


def risk_scores(z, train, test, data):
    case, groups = zip(*sets(train, data), strict=True)
    mask = np.zeros((len(case), len(z)), bool)
    for j, g in enumerate(groups):
        mask[j, g] = True

    def criterion(b):
        vals = z @ b
        m = np.where(mask, vals, -np.inf)
        value = (logsumexp(m, axis=1) - vals[list(case)]).mean() + 0.015 * b @ b
        grad = (softmax(m, axis=1) @ z - z[list(case)]).mean(axis=0) + 0.03 * b
        return value, grad

    sol = minimize(
        criterion, np.zeros(z.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-8}
    )
    if np.linalg.norm(sol.jac) > 1e-6:
        raise ValueError("Second fit failed")
    v = z @ sol.x
    err = []
    correct = []
    for i, g in sets(test, data):
        err.append(np.log(np.exp(v[g] - v[i]).mean()))
        for j in g:
            if data[4][i] < data[4][j]:
                correct.append(0.5 if abs(v[i] - v[j]) < 1e-10 else float(v[i] > v[j]))
    return err, correct


def check(name, data, keys, w):
    main = json.loads((evaluate.HERE / (name + ".json")).read_text())["main"]
    site, c, a, *_ = data
    time = name == "followup"
    split = sim.folds(site)
    loss = {k: [] for k in keys}
    correct = {k: [] for k in keys}
    for j in range(5):
        train = np.where(split != j)[0]
        test = np.where(split == j)[0]
        if set(site[train]) & set(site[test]):
            raise ValueError("Site overlap")
        cols = designs(a, c, train, w, time)
        for k in keys:
            x = cols[k]
            sd = x[train].std(axis=0)
            z = (x - x[train].mean(axis=0)) / np.where(sd < 1e-10, 1, sd)
            if time:
                ls, cc = risk_scores(z, train, test, data)
                loss[k].extend(ls)
                correct[k].extend(cc)
            else:
                y = data[3]
                mean = y[train].mean()
                mat = np.vstack(
                    [z[train], np.sqrt(0.03 * len(train)) * np.eye(z.shape[1])]
                )
                rhs = np.r_[y[train] - mean, np.zeros(z.shape[1])]
                b = np.linalg.lstsq(mat, rhs, rcond=None)[0]
                loss[k].extend((np.clip(mean + z[test] @ b, 0, 1) - y[test]) ** 2)
    for k in keys:
        if time:
            verify(len(correct[k]), main["pairs"])
            verify(len(loss[k]), main["scored"])
            verify(np.mean(correct[k]), main["concordance"][k])
            verify(np.mean(loss[k]), main["loss"][k])
        else:
            verify(len(loss[k]), main["n"])
            verify(np.mean(loss[k]), main["scores"][k]["brier"])
    print(name, "point estimates agree")


def main(folder):
    panels = assay.load_panels(folder, False)
    saved = json.loads((evaluate.HERE / "assay.json").read_text())
    for key, group in zip(("paper", "authors"), panels, strict=True):
        verify(enzyme(group), saved[key]["weights"])
    w = enzyme(panels[0])
    check(
        "results",
        evaluate.select(sources.load(folder))[0],
        ["clinical", "control", "linked"],
        w,
    )
    check(
        "bridge",
        bridge.select(sources.load(folder, False, 180))[0],
        ["clinical", "control", "activity", "activity_damage"],
        w,
    )
    check(
        "followup",
        followup.cohort(sources.load(folder, entry=True))[0],
        [*followup.BASIC, "clinical_activity"],
        w,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
