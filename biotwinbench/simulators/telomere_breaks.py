"""Sample-held-out models of the difference between two chromosome arms."""

import numpy as np

PENALTIES = (0.01, 0.1, 1.0, 10.0)


def prepare(tl, size, counts, mode="main"):
    keep = np.isfinite(tl).all(axis=-1)
    if mode != "all":
        keep[:, np.array([13, 14, 15, 21, 22]) - 1] = False
    count = np.concatenate([counts.sum(-1, keepdims=True), counts], axis=-1)
    if mode == "present":
        keep &= (count[..., 0] > 0).all(axis=-1)
    group, chrom = np.nonzero(keep)
    if np.bincount(group, minlength=len(tl)).min() < 3:
        raise ValueError("Insufficient observed pairs")
    median = np.nanmedian(tl, axis=(1, 2))
    mad = np.nanmedian(abs(tl - median[:, None, None]), axis=(1, 2))
    local = tl[group, chrom] - median[group, None]
    static = np.column_stack(
        [np.log(size[chrom]), np.eye(len(size))[chrom], median[group], mad[group]]
    )
    rates = np.log1p(100 * count[group, chrom] / size[chrom, :, None])
    y = (rates[:, 0] - rates[:, 1]).T
    # Reconstruct one chromosome using counts on other chromosomes only.
    rest = []
    for v in (y, abs(y)):
        out = np.zeros_like(v)
        for i in range(len(tl)):
            take = group == i
            out[:, take] = (v[:, take].sum(axis=1, keepdims=True) - v[:, take]) / (
                take.sum() - 1
            )
        rest.append(out)
    return group, chrom, y, static, local, np.stack(rest, axis=-1), tl


def extra(pair):
    return np.concatenate(
        [pair, pair**2, np.prod(pair, axis=-1, keepdims=True)], axis=-1
    )


def design(data, training, conditional):
    _g, c, y, static, pair, rest, tl = data
    means = np.nanmean(tl[training], axis=0)
    if not np.isfinite(means[c]).all():
        raise ValueError("Unseen arms in training")
    a = np.column_stack([static, means[c]])
    a = np.broadcast_to(a, (len(y), *a.shape))
    if conditional:
        a = np.concatenate([a, rest], axis=-1)
    return a, np.concatenate([a, np.broadcast_to(extra(pair), (*y.shape, 5))], axis=-1)


def weights(group):
    ids, n = np.unique(group, return_counts=True)
    return (ids[:, None] == group) / n[:, None]


def path(x, y, group, train, test):
    w = weights(group[train]).mean(axis=0)
    xx = x[:, train]
    mu = w @ xx
    target = y[:, train] @ w
    sd = np.sqrt(w @ ((xx - mu[:, None, :]) ** 2))
    sd[sd < 1e-10] = 1
    z = (xx - mu[:, None, :]) / sd[:, None, :]
    d = z.transpose(0, 2, 1) * w
    gram = d @ z
    rhs = d @ (y[:, train] - target[:, None])[:, :, None]
    co = np.linalg.solve(
        gram[:, None] + np.eye(x.shape[-1]) * np.array(PENALTIES)[None, :, None, None],
        rhs[:, None],
    )[:, :, :, 0]
    co = np.concatenate([co, np.zeros_like(co[:, :1])], axis=1) / sd[:, None, :]
    pred = (x[:, test] - mu[:, None, :]) @ co.transpose(0, 2, 1) + target[:, None, None]
    return pred, co


def fit(data, i, conditional):
    g, _, y, _, _, _, tl = data
    train = np.arange(len(tl)) != i
    losses = [[], []]
    folds = np.random.default_rng(54000 + i).permutation(np.flatnonzero(train))
    for validation in np.array_split(folds, 5):
        use = train.copy()
        use[validation] = False
        test = np.isin(g, validation)
        w = weights(g[test]).mean(axis=0)
        for store, x in zip(losses, design(data, use, conditional), strict=True):
            pred, _ = path(x, y, g, use[g], test)
            store.append(w @ ((pred - y[:, test, None]) ** 2))
    preds = []
    for store, x in zip(losses, design(data, train, conditional), strict=True):
        best = len(PENALTIES) - np.argmin(np.mean(store, 0)[:, ::-1], axis=1)
        pred, co = path(x, y, g, train[g], g == i)
        ids = np.arange(len(y))
        preds.append(pred[ids, :, best])
        selected = co[ids, best, -5:]
    return *preds, selected


def run(data, conditional, draws=999):
    g, _, y, _, pair, _, tl = data
    rng = np.random.default_rng(54002)
    pred = np.empty((4, *y.shape))
    shuffled = []
    for i in range(len(tl)):
        ref, linked, coeff = fit(data, i, conditional)
        take = g == i
        v = pair[take]
        base = linked - coeff @ extra(v).T
        swap = base + coeff @ extra(v[:, ::-1]).T
        permuted = extra(v)[np.argsort(rng.random((draws, len(v))), axis=1)]
        fake = base + coeff @ permuted.transpose(0, 2, 1)
        shuffled.append(((fake - y[:, take]) ** 2).mean(-1))
        pred[:, :, take] = np.stack([np.zeros_like(ref), ref, linked, swap])
    return pred, np.mean(shuffled, axis=0)


def summarize(data, conditional):
    g, _, y, *_ = data
    pred, shuffled = run(data, conditional)
    w = weights(g)
    n = len(w)
    rng = np.random.default_rng(54540)
    draws = rng.multinomial(n, np.ones(n) / n, 10000) / n
    losses = (pred - y) ** 2 @ w.T
    order = (0.5 + 0.5 * np.sign(pred) * np.sign(y)) @ w.T
    output = []
    for j in range(len(y)):
        l = losses[:, j]
        total = l.mean(-1)
        gain = 100 * (1 - total[2] / total[1])
        limits = np.percentile(100 * (1 - (draws @ l[2]) / (draws @ l[1])), [2.5, 97.5])
        sub = 100 * (1 - (l[2].sum() - l[2]) / (l[1].sum() - l[1]))
        ties = int(np.sum(shuffled[:, j] <= total[2] + 1e-12))
        output.append(
            {
                "mse": total.tolist(),
                "order": order[:, j].mean(-1).tolist(),
                "reduction": [gain, *limits],
                "omit": [float(sub.min()), float(sub.max())],
                "shuffled_at_least_as_good": ties,
                "shuffles": len(shuffled),
                "vs_swap": 100 * (1 - total[2] / total[3]),
                "vs_zero": 100 * (1 - total[2] / total[0]),
            }
        )
    return output
