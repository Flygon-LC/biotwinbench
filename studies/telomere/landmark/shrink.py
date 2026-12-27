"""Separate functional regularization, plus the cost of averaging prior readings."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from studies.telomere.landmark.linked import boot, compact, design, fetch, fit, folds


def candidates(x, y, test):
    a = x.shape[1] - 8
    grid = 10.0 ** np.arange(-3, 3)
    w, b = fit(x[:, :a], y, grid)
    basic = test[:, :a] @ w + b
    sd = x.std(0)
    sd[sd < 1e-12] = 1
    z = (x - x.mean(0)) / sd
    grid2 = np.array([[p] * a + [q] * 8 for p in grid for q in grid])
    gram = z.T @ z / len(y)
    w = np.linalg.solve(
        gram + np.eye(len(gram)) * grid2[:, :, None],
        (z.T @ (y - y.mean()) / len(y))[None, :, None],
    )[:, :, 0]
    return np.c_[basic, ((test - x.mean(0)) / sd) @ w.T + y.mean()]


def refit(v, family, seed, name):
    inputs = design(v)
    y = v[:, 2, 3]
    x = np.c_[inputs[name], inputs["linked"][:, -8:]]
    outer = folds(family, 5, seed)
    p = np.zeros((len(y), 2))
    swap = np.zeros((500, len(y)))
    used = 0
    for f in range(5):
        train = outer != f
        inner = folds(family[train], 4, seed + 117 + f)
        err = np.zeros(42)
        a, b = x[train], y[train]
        for l in range(4):
            t = inner != l
            err += np.sum((candidates(a[t], b[t], a[~t]) - b[~t, None]) ** 2, axis=0)
        best = np.argmin(err)
        used += int(best >= 6)
        test = x[~train]
        p[~train] = candidates(a, b, test)[:, [np.argmin(err[:6]), best]]
        if seed == 4300:
            rng = np.random.default_rng(seed + 701 + f)
            term = (
                p[~train, 1]
                - candidates(a, b, np.c_[test[:, :-8], np.zeros_like(test[:, -8:])])[
                    :, best
                ]
            )
            part = v[~train, 1, 2] * 100 + np.floor(v[~train, 1, 0] / 10)
            perm = np.tile(term, (500, 1))
            for u in np.unique(part):
                m = part == u
                perm[:, m] = rng.permuted(perm[:, m], axis=1)
            swap[:, ~train] = p[~train, 1] + (perm - term)
    loss = (p - y[:, None]) ** 2
    other = (swap - y) ** 2
    return loss, used, int(np.sum(other.mean(1) <= loss[:, 1].mean() + 1e-14))


def describe(v, family):
    x, y, z = v[:, :, 3].T

    def weight(a, b, c):
        return float(np.clip((a - b) @ (c - b) / ((a - b) @ (a - b)), 0, 1))

    labels = folds(family, 5, 4300)
    pred = np.zeros(len(z))
    for f in range(5):
        t = labels != f
        pred[~t] = y[~t] + weight(x[t], y[t], z[t]) * (x[~t] - y[~t])
    e = {"repeat": y - z, "half": (x + y) / 2 - z, "trained": pred - z}
    diff = e["half"] ** 2 - e["repeat"] ** 2
    gaps = [diff[family != g].mean() for g in np.unique(family)]
    return {
        "n": len(z),
        "oracle": weight(x, y, z),
        "mse": {k: np.mean(vv**2) for k, vv in e.items()},
        "mae": {k: np.mean(abs(vv)) for k, vv in e.items()},
        "half_wins": (diff < 0).sum(),
        "total_excess": diff.sum(),
        "five_largest_positive": np.sort(np.maximum(diff, 0))[-5:].sum(),
        "family_range": [min(gaps), max(gaps)],
        "trained_gain": boot(family, {k: v**2 for k, v in e.items()}, "trained"),
    }


def study(cache):
    if (
        sha256(Path(__file__).with_name("SHRINK.md").read_bytes()).hexdigest()
        != "bf3045dd33c452e4d32641073a30fe34209fffc23e25f9a91ce878eeefc3ab7b"
    ):
        raise ValueError("plan change")
    family, v = fetch(cache, False)
    v[:, :, 3] = np.log(v[:, :, 3])
    ans = {"all": describe(v, family)}
    for i in np.unique(v[:, 0, 1]):
        t = v[:, 0, 1] == i
        if t.sum() >= 25:
            ans[str(int(i))] = describe(v[t], family[t])
    t = np.isfinite(v[:, :2, 4:]).all((1, 2))
    for key in ("history", "quadratic"):
        runs = [refit(v[t], family[t], s, key) for s in range(4300, 4310)]
        loss, used, c = runs[0]
        ans[key] = {
            "gain": boot(family[t], {"base": loss[:, 0], "plus": loss[:, 1]}, "plus"),
            "swaps_at_least_as_good": c,
            "folds_used": used,
            "total_used": sum(r[1] for r in runs),
            "split_gains": [
                100 * (1 - e[:, 1].mean() / e[:, 0].mean()) for e, _, _ in runs
            ],
        }
    return compact(ans)
