"""Follow-up with training uncertainty, alternative pairs and local refits."""

import networkx as nx
import numpy as np

from biotwinbench.simulators.telomere_triangulation import (
    INPUTS,
    REPORT,
    standard,
    us_weights,
)


def pair_sensitivity(x, rng):
    z = standard(x)
    dist = np.linalg.norm(z[:, None, :2] - z[None, :, :2], axis=-1)
    graph = nx.from_numpy_array(dist + 1.0)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    ids = np.array(sorted(tuple(sorted(v)) for v in nx.min_weight_matching(graph)))
    w = us_weights()[-1]
    e = z[:, :3] @ w - z[:, 3]

    def gaps(i, j):
        d = w[2] * (z[j, 2] - z[i, 2])
        return 2 * d * (e[i] - e[j] + d)

    a, b = ids.T
    delta = gaps(a, b)
    p = (1 + np.sum(rng.integers(0, 2, (19999, len(a))) @ delta <= 1e-12)) / 20000
    alt = []
    for _ in range(500):
        order = list(rng.permutation(len(z)))
        s = 0
        while len(order) >= 2:
            i = order.pop()
            j = order.pop(int(np.argmin(dist[i, order])))
            s += gaps(i, j)
        alt.append(s / (len(a) * 2))
    return {
        "optimal_p": p,
        "mean_distance": dist[a, b].mean(),
        "increase": delta.mean() / 2,
        "random_positive": int(np.sum(np.array(alt) > 0)),
        "random_range": np.quantile(alt, [0.025, 0.975]),
    }


def refit(x, counts):
    """Batch weighted LOO ridge. Exclude all copies at each validation step."""
    counts = np.asarray(counts)
    n = counts.sum(axis=1)[:, None] - np.c_[counts, np.zeros(len(counts))]
    aug = np.c_[x, np.ones(len(x))]
    outer = aug[:, :, None] * aug[:, None, :]
    sums = np.einsum("bn,nij->bij", counts, outer)
    sums = (
        sums[:, None]
        - np.c_[counts, np.zeros(len(counts))][:, :, None, None]
        * np.concatenate([outer, outer[:1]])[None]
    )
    means = sums[..., :4, 4] / n[..., None]
    cov = (
        sums[..., :4, :4] / n[..., None, None]
        - means[..., None, :] * means[..., :, None]
    )
    scale = np.sqrt(np.diagonal(cov, axis1=-1, axis2=-2))
    r = cov / scale[..., None, :] / scale[..., :, None]
    grid = np.array([0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    w = np.linalg.solve(
        r[:, None, :, :3, :3] + grid[None, :, None, None, None] * np.eye(3),
        r[:, None, :, :3, 3:],
    )
    z = (x[None, :, :3] - means[:, :-1, :3]) / scale[:, :-1, :3]
    pred = means[:, None, :-1, 3] + scale[:, None, :-1, 3] * np.sum(
        z[:, None] * w[:, :, :-1, :, 0], axis=-1
    )
    best = np.argmin(np.sum(counts[:, None] * (pred - x[:, 3]) ** 2, axis=-1), axis=1)
    return w[np.arange(len(best)), best, -1, :, 0]


def two_groups(x, t, rng):
    effects = []
    for _ in range(40):
        draws = rng.integers(0, len(x), (50, len(x)))
        counts = rng.multinomial(len(t), np.ones(len(t)) / len(t), size=50)
        weights = refit(t, counts)
        z = standard(x[draws])
        errs = z[:, :, :3] @ us_weights()[-1] - z[:, :, 3]
        alt = np.sum(z[:, :, :3] * weights[:, None], axis=2) - z[:, :, 3]
        effects.extend(100 * (1 - (errs**2).mean(1) / (alt**2).mean(1)))
    return np.quantile(effects, [0.025, 0.5, 0.975])


def local(x):
    trials = {"raw_flow": x[:, 2]}
    cols = {"aq": [0, 1], "af": [0, 2], "all": [0, 1, 2]}
    for k, j in cols.items():
        u = x[:, j]
        a, b = np.triu_indices(len(j))
        for label, inputs in [(k, u), (k + "_quadratic", np.c_[u, u[:, a] * u[:, b]])]:
            preds = []
            for i in range(len(x)):
                t = np.delete(np.c_[inputs, x[:, 3]], i, axis=0)
                # Internal column 3 is TRF in ridge_fit. Here features can exceed three.
                preds.append(nested(t, inputs[i]))
            trials[label] = np.array(preds)
    for k, w in [("US", us_weights()[-1]), ("mean", np.array([0.0, 0.5, 0.5]))]:
        preds = []
        for i in range(len(x)):
            t = np.delete(x, i, axis=0)
            u = t[:, :3]
            s = standard(u) @ w
            test = ((x[i, :3] - u.mean(0)) / u.std(0)) @ w
            preds.append(t[:, 3].mean() + test * (s @ t[:, 3]) / (s @ s))
        trials[k] = np.array(preds)
    err = {k: (v - x[:, 3]) ** 2 for k, v in trials.items()}
    delta = err["aq"] - err["all"]
    return {
        "native_mse": {k: v.mean() for k, v in err.items()},
        "rows_better": int((delta > 0).sum()),
        "total_reduction": delta.sum(),
        "largest": delta.max(),
        "remaining_gain": 100
        * (delta.sum() - delta.max())
        / (err["aq"].sum() - err["aq"][delta.argmax()]),
    }


def nested(t, x):
    inner = t[np.where(~np.eye(len(t), dtype=bool))[1].reshape(len(t), -1)]
    samples = inner

    def predict(a, test, g):
        z = standard(a)
        m = z[..., :-1]
        q = np.swapaxes(m, -1, -2) / a.shape[-2]
        b = np.linalg.solve(q @ m + g * np.eye(len(x)), q @ z[..., -1:])[..., 0]
        avg = a.mean(-2)
        sd = a.std(-2)
        return avg[..., -1] + sd[..., -1] * np.sum(
            (test - avg[..., :-1]) / sd[..., :-1] * b, axis=-1
        )

    grid = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    g = min(
        grid, key=lambda p: np.sum((predict(samples, t[:, :-1], p) - t[:, -1]) ** 2)
    )
    return predict(t, x, g)


def reverse(groups):
    r = np.mean([np.corrcoef(x.T) for x, _ in groups.values()], axis=0)
    result = {}
    for k, v in zip(("DC", "relatives"), REPORT, strict=True):
        t = np.eye(4)
        i, j = np.triu_indices(4, 1)
        t[i, j] = t[j, i] = np.r_[v[:3], np.sqrt(v[3:])]
        loss = {}
        for name, c in INPUTS.items():
            b = np.r_[np.zeros(3), -1.0]
            b[c] = np.linalg.solve(r[np.ix_(c, c)], r[c, 3])
            loss[name] = b @ t @ b
        result[k] = loss
    return result


def checks(groups):
    rng = np.random.default_rng(42433)
    ans = {"reverse": reverse(groups)}
    for k, (x, _) in groups.items():
        t = groups["controls" if k == "series" else "series"][0]
        ans[k] = {
            "swap": pair_sensitivity(x, rng),
            "refit": two_groups(x, t, rng),
            "local": local(x),
        }
        ans[k]["precision"] = precision(x, ans[k]["local"]["native_mse"]["all"])
    return ans


def precision(x, score):
    """Use exact integer hundredths for order comparisons."""
    from biotwinbench.simulators.telomere_triangulation import order_bound

    q = x[:, 1]
    units = np.rint(q * 100)
    if np.max(abs(q * 100 - units)) > 1e-8:
        raise ValueError("unexpected precision")
    lo = order_bound(units[:, None], x[:, 3])["lower"]
    if lo <= score:
        raise ValueError("no initial gap")
    rows = []
    for k in range(int(np.ptp(units)) + 1):
        r = order_bound(units[:, None], x[:, 3], separation=k + 1)
        rows.append({"above_radius": k / 200, "mse": r["upper"]})
        if r["upper"] <= score:
            return rows
    raise ArithmeticError("unconstrained fit failed")
