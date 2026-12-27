"""Separate pair construction, scoring and BFGS fits for both product comparisons."""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def table(st, linked):
    rows = np.column_stack([st.demo, st.panels])
    if linked:
        product = st.panels[:, 5] * st.panels[:, 6]
        rows = np.column_stack([rows, (product - product.mean()) / product.std()])
    pairs = []
    for a, b in combinations(range(len(rows)), 2):
        if st.time[b] < st.time[a]:
            a, b = b, a
        if st.time[b] > st.time[a] and st.status[a] == 1:
            pairs.append((a, b))
    return np.asarray([rows[i] - rows[j] for i, j in pairs])


def solve(x, p):
    def objective(b):
        margins = x @ b
        return np.logaddexp(0, -margins).mean() + p * (b @ b) / 2, p * b - x.T @ expit(
            -margins
        ) / len(x)

    r = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-10},
    )
    if np.max(np.abs(r.jac)) > 1e-7:
        raise ArithmeticError("Solver failure")
    return r.x


def check(studies, report):
    for k in ("27957", "93606"):
        scores = report[k]
        for key in ("link", "add"):
            x = table(studies["28042"], key == "link")
            y = table(studies[k], key == "link")
            r = scores["scores"][key]
            b = solve(x, r["penalty"])
            margins = y @ b
            loss = -np.mean(np.log(expit(margins)))
            c = np.mean(np.where(margins > 0, 1.0, np.where(margins < 0, 0.0, 0.5)))
            if (
                len(y) != scores["pairs"]
                or abs(c - r["c"]) > 1e-6
                or abs(loss - r["loss"]) > 1e-6
            ):
                raise ValueError("Audit mismatch")
