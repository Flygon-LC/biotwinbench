"""Hindsight ceilings and independent least squares refits for the all-event contrast."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_breaks as model

from .sources import HERE, load

PLAN = "277e8e7c82b76047041f725087e134cb33c0d23a1ae2afc0b916f44828c5214e"


def literal(data, conditional):
    group, c, ys, static, pair, other, tl = data
    y = ys[0]

    def paths(indices, test):
        use = np.isin(group, indices)
        w = model.weights(group[use]).mean(0)
        mu = w @ y[use]
        x = np.column_stack([static, np.nanmean(tl[indices], axis=0)[c]])
        if conditional:
            x = np.column_stack([x, other[0]])
        outputs = []
        for design in [x, np.column_stack([x, model.extra(pair)])]:
            centered = design - np.average(design[use], weights=w, axis=0)
            sd = np.maximum(
                np.average(centered[use] ** 2, weights=w, axis=0) ** 0.5, 1e-10
            )
            z = centered / sd
            predictions = [np.full(test.sum(), mu)]
            for penalty in (10.0, 1.0, 0.1, 0.01):
                matrix = np.vstack(
                    [
                        z[use] * np.sqrt(w[:, None]),
                        np.sqrt(penalty) * np.eye(z.shape[1]),
                    ]
                )
                response = np.r_[(y[use] - mu) * np.sqrt(w), np.zeros(z.shape[1])]
                coef = np.linalg.lstsq(matrix, response, rcond=None)[0]
                predictions.append(mu + z[test] @ coef)
            outputs.append(predictions)
        return np.array(outputs)

    result = np.empty((2, len(group)))
    for i in range(len(tl)):
        ids = np.delete(np.arange(len(tl)), i)
        err = []
        for fold in np.array_split(
            np.random.default_rng(54000 + i).permutation(ids), 5
        ):
            mask = np.isin(group, fold)
            err.append(
                np.mean(
                    [
                        (
                            (paths(np.setdiff1d(ids, fold), mask) - y[mask])[
                                :, :, group[mask] == k
                            ]
                            ** 2
                        ).mean(-1)
                        for k in fold
                    ],
                    0,
                )
            )
        best = np.argmin(np.mean(err, 0), axis=1)
        pred = paths(ids, group == i)
        result[:, group == i] = pred[np.arange(2), best]
    return result


def maximum(x, resid, w):
    base = w @ (resid**2)
    b = np.linalg.lstsq(x * np.sqrt(w[:, None]), resid * np.sqrt(w), rcond=None)[0]
    err = resid - x @ b
    np.testing.assert_allclose(w @ (err**2) + w @ ((x @ b) ** 2), base)
    return 100 * (1 - w @ (err**2) / base)


def run(folder):
    if sha256((HERE / "CEILING.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed analysis plan")
    data = model.prepare(*load(folder))
    g, c, y, _, pair, *_ = data
    result = {"plan": PLAN}
    for conditional, name in enumerate(["baseline", "conditional"]):
        rng = np.random.default_rng(54562)
        pred, _ = model.run(data, conditional, 1)
        ref, linked = pred[1:3, 0]
        np.testing.assert_allclose(
            literal(data, conditional), pred[1:3, 0], rtol=0, atol=1e-8
        )
        w = model.weights(g).mean(0)
        residual = y[0] - ref
        delta = linked - ref
        scale = w @ residual**2
        a = 100 * (w @ delta**2) / scale
        b = 200 * (w @ (residual * delta)) / scale
        k = float(np.clip(b / (2 * a), 0, 1)) if a > 0 else 0.0
        x = model.extra(pair)
        within = x.copy()
        for j in np.unique(c):
            within[c == j] -= np.average(x[c == j], axis=0, weights=w[c == j])
        diff = (pair[:, 0] - pair[:, 1])[:, None]
        best = maximum(x, residual, w)
        omitted = []
        groups = [np.flatnonzero(g == j) for j in np.unique(g)]
        for ids in groups:
            sub = w.copy()
            sub[ids] = 0
            omitted.append(maximum(x, residual, sub / sub.sum()))
        random = []
        for _ in range(999):
            index = np.arange(len(g))
            for ids in groups:
                index[ids] = rng.permutation(ids)
            random.append(maximum(x[index], residual, w))
        result[name] = {
            "best_weight": k,
            "mix": b * k - a * k * k,
            "curve": [b, a],
            "one": maximum(diff, residual, w),
            "five": best,
            "within": maximum(within, residual, w),
            "deletions": [min(omitted), max(omitted)],
            "random": np.percentile(random, [5, 50, 95]).tolist(),
            "random_at_least_as_good": int(np.sum(np.asarray(random) >= best)),
        }
    return result
