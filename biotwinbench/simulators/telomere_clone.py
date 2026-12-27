"""Transfer a mutation-burden slope between paired blood-cell group contrasts."""

from itertools import combinations_with_replacement

import numpy as np


def contrasts(panels, median=False, draws=9999):
    rng = np.random.default_rng(55031)
    levels = sorted({k for _, v in panels for k, *_ in v})
    batches = []
    shuffles = []
    observed = []
    for ix, (person, groups) in enumerate(panels):
        features = []
        for label, x, y, d in groups:
            if (
                len(x) < 3
                or len(x) != len(y)
                or len(d) != len(y)
                or not np.all(np.isfinite([x, y, d]))
                or np.min([x, y, d]) <= 0
            ):
                raise ValueError("Check observations")
            u, v = [
                np.log(np.median(a)) if median else np.log(a).mean() for a in (x, y)
            ]
            h, t = np.log(len(x)), np.log(d).mean()
            features.append(
                [u, v, h, t, h * h, h * t, t * t, *[label == j for j in levels]]
            )
        z = np.asarray(features)
        i, j = np.triu_indices(len(groups), 1)
        fake = z[:, 0][np.argsort(rng.random((draws, len(groups))), axis=1)]
        batches.extend([(person, ix)] * len(i))
        observed.append(z[i] - z[j])
        shuffles.append(fake[:, i] - fake[:, j])
    return np.array(batches), np.concatenate(observed), np.concatenate(shuffles, axis=1)


def weights(keys):
    people = np.unique(keys[:, 0])
    w = (people[:, None] == keys[:, 0]).astype(float)
    w /= np.unique(keys[:, 1], return_counts=True)[1][
        np.unique(keys[:, 1], return_inverse=True)[1]
    ]
    return w / w.sum(1, keepdims=True)


def slope(x, y, w):
    norm = w @ (x * x)
    if norm <= 0:
        raise ValueError("No burden contrasts")
    return min(0.0, w @ (x * y) / norm)


def source(data):
    keys, z, _ = data
    w = weights(keys)
    x, y = z[:, :2].T
    return slope(x, y, w.mean(0)), [
        slope(x, y, a) for a in (w.sum(0) - w) / (len(w) - 1)
    ]


def path(x, y, keys, train, test):
    w = weights(keys[train]).mean(0)
    scale = np.sqrt(w @ (x[train] ** 2))
    scale[scale < 1e-10] = 1
    a = x[train] / scale
    gram = (a.T * w) @ a
    rhs = (a.T * w) @ y[train]
    coef = np.linalg.solve(
        gram + np.eye(len(scale)) * np.array([0.01, 0.1, 1.0, 10.0])[:, None, None],
        rhs[None],
    )
    pred = x[test] / scale @ coef
    return np.concatenate((pred, np.zeros_like(pred[:1])))


def refit(x, y, keys):
    pred = np.zeros_like(y)
    g = keys[:, 0]
    for i in np.unique(g):
        outer = g != i
        loss = []
        for k in np.unique(g[outer]):
            mask = g == k
            p = path(x, y, keys, outer & ~mask, mask)
            loss.append(weights(keys[mask])[0] @ ((p - y[mask]) ** 2))
        best = 4 - np.argmin(np.mean(loss, axis=0)[::-1], axis=0)
        pred[~outer] = path(x, y, keys, outer, ~outer)[best, :, np.arange(y.shape[1])].T
    return pred


def predict(data, slopes):
    keys, z, _ = data
    x, y = z[:, :2].T
    offset = x[:, None] * np.array(slopes)
    responses = y[:, None] - offset
    preds = {"zero": np.zeros_like(responses), "clock": offset}
    for label, values in (("size", z[:, 2:4]), ("label", z[:, 2:])):
        preds[label] = refit(values, responses, keys) + offset
    preds["local"] = refit(np.column_stack((z[:, 2:], x)), y[:, None], keys)
    return preds


def bootstrap(n):
    # Enumerate all multiplicities of n draws with replacement.
    if n < 2 or n > 10:
        raise ValueError("Small groups only")
    from math import factorial

    counts = np.array(
        [
            np.bincount(v, minlength=n)
            for v in combinations_with_replacement(range(n), n)
        ]
    )
    mass = (
        factorial(n)
        / np.prod(np.array([factorial(i) for i in range(n + 1)])[counts], axis=1)
        / n**n
    )
    return counts / n, mass


def limits(values, prob):
    ix = np.argsort(values)
    return values[ix[np.searchsorted(np.cumsum(prob[ix]), [0.025, 0.975])]].tolist()


def comparison(control, model, boot):
    a = control[:, 0]
    b = model[:, 0]
    draws, prob = boot
    gain = 100 * (1 - b.mean() / a.mean())
    v = 100 * (1 - (draws @ b) / (draws @ a))
    omit = 100 * (1 - (b.sum() - b) / (a.sum() - a))
    train = 100 * (1 - model[:, 1:].mean(0) / a.mean())
    return {
        "gain": [gain, *limits(v, prob)],
        "leave_test": [omit.min(), omit.max()],
        "leave_source": [train.min(), train.max()],
    }


def score(data, rate, omit):
    keys, z, fake = data
    w = weights(keys)
    x, y = z[:, :2].T
    boot = bootstrap(len(w))
    preds = predict(data, [0, rate, *omit])
    loss = {k: w @ ((v - y[:, None]) ** 2) for k, v in preds.items()}
    out = {}
    for label, alt in [
        ("zero", "clock"),
        ("size", "size"),
        ("label", "label"),
        ("local", "label"),
    ]:
        base = loss[label][:, :1]
        linked = loss[alt][:, 1:]
        out[label] = comparison(base, linked, boot)
        out[label]["rmse"] = [np.sqrt(base.mean()), np.sqrt(linked[:, 0].mean())]
        out[label]["order"] = [
            w.mean(0) @ (0.5 + 0.5 * np.sign(y) * np.sign(a))
            for a in (preds[label][:, 0], preds[alt][:, 1])
        ]
    err = preds["label"][:, 1] - y
    wrong = (err[None, :] + rate * (fake - x)) ** 2 @ w.mean(0)
    out["shuffled_as_good"] = int((wrong <= loss["label"][:, 1].mean() + 1e-14).sum())
    out["shuffles"] = len(wrong)
    out["rate"] = rate
    out["source_range"] = [min(omit), max(omit)]
    out["people"] = len(w)
    out["panels"] = len(set(keys[:, 1]))
    out["pairs"] = len(y)
    return out
