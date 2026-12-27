"""Best achievable loss under a monotone conversion, and held-person controls."""

from hashlib import sha256

import numpy as np

from . import sources

PLAN = "27a4068ec9d879b3e41f34f8d385e41a521718d2afeb29b45a22c3f2cacc46a9"


def increments(x):
    cuts = np.unique(x)[:-1]
    return (x[:, 0, None] > cuts).astype(float) - (x[:, 1, None] > cuts)


def best(x, loss, offset=False):
    from scipy.optimize import nnls

    a = increments(x)
    y = loss.copy()
    if offset:
        a -= a.mean(0)
        y -= y.mean()
    w, _ = nnls(a, y, maxiter=5000)
    r = y - a @ w
    # For any feasible fitted vector f, r @ f <= 0, up to numerical accuracy.
    violation = max(0.0, (r @ a).max(initial=0))
    gap = abs(r @ (y - r))
    if violation > 1e-8 or gap > 1e-8:
        raise ArithmeticError("Optimality check failed")
    return {
        "fraction": float((r @ r) / (y @ y)),
        "rmse": float(np.sqrt(np.mean(r**2))),
        "violation": float(violation),
        "gap": float(gap),
    }


def regression(x, y, test, penalty):
    sd = x.std(0)
    sd[sd == 0] = 1
    z = (x - x.mean(0)) / sd
    step = np.linalg.solve(
        z.T @ z + len(x) * penalty * np.eye(z.shape[1]), z.T @ (y - y.mean())
    )
    return y.mean() + ((test - x.mean(0)) / sd) @ step


def holdout(x, y):
    rows = []
    for j in range(len(x)):
        train = np.arange(len(x)) != j
        a, b = x[train], y[train]
        response = b[:, 0] - b[:, 1]
        loss = y[j, 0] - y[j, 1]
        tests = np.array([x[j]])
        level = regression(a.reshape(-1, 1), b.ravel(), tests.reshape(-1, 1), 0.0)
        slope = regression(
            (a[:, 0] - a[:, 1])[:, None],
            response,
            (tests[:, 0] - tests[:, 1])[:, None],
            0.0,
        )
        row = {
            "constant": (loss - response.mean()) ** 2,
            "level": (loss - level[0] + level[1]) ** 2,
            "slope": (loss - slope[0]) ** 2,
        }
        design = np.column_stack([y[:, 0], x])
        for cols, key in [(1, "own"), (2, "early"), (3, "joint")]:
            pred = regression(design[train, :cols], b[:, 1], design[[j], :cols], 0.1)
            row[key] = (pred[0] - y[j, 1]) ** 2
        for k, start in [("wrong_later", 2), ("wrong_both", 1)]:
            wrong = design[train].copy()
            wrong[:, :start] = design[j, :start]
            pred = regression(design[train], b[:, 1], wrong, 0.1)
            row[k] = np.mean((pred - y[j, 1]) ** 2)
        rows.append(row)
    return {k: np.array([z[k] for z in rows]) for k in rows[0]}


def evaluate(x, y):
    loss = y[:, 0] - y[:, 1]
    disagree = (x[:, 0] - x[:, 1]) * loss <= 0
    out = {
        "level_r": [
            float(np.corrcoef(a, b)[0, 1]) for a, b in zip(x.T, y.T, strict=True)
        ],
        "change_r": float(np.corrcoef(x[:, 0] - x[:, 1], loss)[0, 1]),
        "opposite": int(((x[:, 0] - x[:, 1]) * loss < 0).sum()),
        "source_ties": int((x[:, 0] == x[:, 1]).sum()),
        "target_ties": int((loss == 0).sum()),
        "sign_floor": float(loss[disagree] @ loss[disagree] / (loss @ loss)),
    }
    n = len(x)
    masks = ~np.eye(n, dtype=bool)
    for key, offset in [("static", False), ("offset", True)]:
        fit = best(x, loss, offset)
        omit = [best(x[k], loss[k], offset)["fraction"] for k in masks]
        fit["omit"] = [min(omit), max(omit)]
        out[key] = fit
    err = holdout(x, y)
    leave = [holdout(x[m], y[m]) for m in masks]
    boot = np.random.default_rng(280026).multinomial(n, [1 / n] * n, 10000)
    out["rmse"] = {k: float(np.sqrt(v.mean())) for k, v in err.items()}
    comparisons = {}
    for key, other in [
        ("early", "own"),
        ("joint", "own"),
        ("joint", "early"),
        ("joint", "wrong_later"),
        ("joint", "wrong_both"),
        ("slope", "constant"),
        ("level", "constant"),
    ]:

        def gain(row, key=key, other=other):
            return float(1 - row[key].mean() / row[other].mean())

        v = [gain(r) for r in leave]
        comparisons[f"{key}_vs_{other}"] = {
            "gain": gain(err),
            "interval": np.quantile(
                1 - (boot @ err[key]) / (boot @ err[other]), [0.025, 0.975]
            ).tolist(),
            "omit": [min(v), max(v)],
        }
    out["comparisons"] = comparisons
    return out


def run(inputs, folder):
    if sha256((sources.HERE / "CALIBRATION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    _, (_, y, _, _), _ = inputs
    _, v = sources.technical(folder, trace=True)
    res = {
        "plan": PLAN,
        "peaks_pp": [float(100 * a.max()) for a in [y, v]],
        "range_bound_pp": float(
            100 * max(abs(y.max() - v.max()), abs(y.min() - v.min()))
        ),
    }
    a = sources.pairs(folder)
    for key, obs in [("raw", a), ("log", np.log(a))]:
        res[key] = {
            "to_blot": evaluate(obs[:, :, 0], obs[:, :, 1]),
            "to_qpcr": evaluate(obs[:, :, 1], obs[:, :, 0]),
        }
    return res
