"""Recheck unrounded forecasts by a different optimizer. Shared loaders."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import mannwhitneyu

from . import evaluate as ev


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
    from scipy.optimize import brentq
    from scipy.special import logit

    res = json.loads((ev.HERE / "results.json").read_text())
    adj = json.loads((ev.HERE / "calibration.json").read_text())
    a, d = ev.load(folder)
    children = np.vstack(a)

    def basis(data):
        x = data[:, 0:1]
        return {
            "amount": x,
            "square": np.c_[x, x**2],
            "canonical": data[:, :2],
            "profile": data[:, 1:-1],
            "joint": data[:, :-1],
            "first": data[:, 1:2],
        }

    for i, k in enumerate(ev.GROUPS):
        test = d[i]
        t = test[:, -1]
        train = d[1 - i]
        y = train[:, -1]
        u, v = basis(train), basis(test)
        j = 1 + np.argmax(abs(np.corrcoef(train[:, 1:].T)[-1, :-1]))
        u["single"] = train[:, j : j + 1]
        v["single"] = test[:, j : j + 1]
        for key in ["amount", "square"]:
            p = second(basis(children)[key], children[:, -1], v[key])
            verify(p, t, res["frozen"][k]["scores"][key])
        for name in u:
            p = second(u[name], y, v[name])
            if name in res["pattern"][k]["scores"]:
                verify(p, t, res["pattern"][k]["scores"][name])
            shift = brentq(
                lambda s, p=p, t=t: expit(logit(p) + s).mean() - t.mean(), -50, 50
            )
            for mode, offset in [
                ("raw", 0),
                ("odds", logit(t.mean()) - logit(y.mean())),
                ("match", shift),
                ("balanced", -logit(y.mean())),
            ]:
                losses = (expit(logit(p) + offset) - t) ** 2
                score = (
                    losses.mean()
                    if mode != "balanced"
                    else (losses[t == 1].mean() + losses[t == 0].mean()) / 2
                )
                np.testing.assert_allclose(
                    score, adj[k]["values"][mode + " error " + name], atol=1e-6, rtol=0
                )
    print("Separate optimizer, rank and frequency correction checks passed.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
