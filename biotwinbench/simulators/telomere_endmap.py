"""Leave-donor-out transfer of relative log telomere profiles across paired samples."""

from itertools import permutations, product

import numpy as np

PENALTIES = 10.0 ** np.arange(-4, 3)
KEYS = ("linear", "matched", "quadratic", "matched_quadratic")
CONTROLS = ("population", "linear", "quadratic")


def center(values):
    return values - values.mean(-1, keepdims=True)


def training_design(x, depth, template, indices, tr, hold, matched, quadratic):
    """Use all source arms, including the opposite end even outside the scoring panel."""
    z = center(x[:, indices])
    opposite = center(x[:, indices ^ 1])
    depth = center(depth[:, indices])

    def raw(rows, inside):
        common = (
            (z[tr].sum(0) - z[rows]) / (len(tr) - 1)
            if inside
            else np.broadcast_to(z[tr].mean(0), (len(rows), len(indices)))
        )
        cols = [indices % 2, template[indices], common, depth[rows], opposite[rows]]
        if matched:
            cols.append(z[rows])
        return np.stack(np.broadcast_arrays(*cols), axis=2).reshape(-1, len(cols))

    rows = raw(tr, True)
    mean, sd = rows.mean(0), rows.std(0)

    def expand(a):
        a = (a - mean) / np.where(sd > 1.0e-12, sd, 1.0)
        if quadratic:
            j, k = np.triu_indices(a.shape[1])
            a = np.c_[a, a[:, j] * a[:, k]]
        return np.c_[a, np.tile(np.eye(len(indices)), (len(a) // len(indices), 1))]

    return expand(rows), expand(raw([hold], False))


def paths(x, depth, template, indices, targets, tr, hold, model):
    train, test = training_design(
        x,
        depth,
        template,
        indices,
        tr,
        hold,
        model.startswith("matched"),
        "quadratic" in model,
    )
    train -= train.mean(0)
    y = targets[tr].ravel()
    u, s, vt = np.linalg.svd(train, full_matrices=False)
    slopes = (s * (u.T @ y))[None, :] / (s**2 + len(y) * PENALTIES[:, None])
    return center(slopes @ vt @ test.T)


def predict(x, depth, template, indices, targets, hold):
    """The held-out target is never read. Every inner fold reconstructs all templates."""
    tr = np.delete(np.arange(len(x)), hold)
    if len(tr) < 3:
        raise ValueError("Need at least four pairs")
    if (
        len(set(indices)) != len(indices)
        or min(indices) < 0
        or max(indices) >= x.shape[1]
        or x.shape[1] % 2
        or x.shape != depth.shape
        or targets.shape != (len(x), len(indices))
        or template.shape != (x.shape[1],)
    ):
        raise ValueError("Mismatched ends")
    if not all(np.isfinite(z).all() for z in (x, depth, template, targets[tr])):
        raise ValueError("Missing values")
    out = {
        "flat": np.zeros(len(indices)),
        "population": targets[tr].mean(0),
        "direct": center(x[hold, indices]),
    }
    for model in KEYS:
        errors = np.zeros(len(PENALTIES))
        for h in tr:
            estimates = paths(
                x, depth, template, indices, targets, tr[tr != h], h, model
            )
            errors += np.mean((estimates - targets[h]) ** 2, axis=1)
        out[model] = paths(x, depth, template, indices, targets, tr, hold, model)[
            errors.argmin()
        ]
    return out


def shortest(y):
    k = len(y) // 3
    v = np.sort(y)[k - 1]
    return (y < v) + (y == v) * ((k - np.sum(y < v)) / np.sum(y == v))


def evaluate(x, depth, template, indices, targets):
    y = center(targets[:, indices])
    preds = [predict(x, depth, template, indices, y, h) for h in range(len(y))]
    mse = {}
    recall = {}
    for k in preds[0]:
        p = np.stack([d[k] for d in preds])
        mse[k] = np.mean((y - p) ** 2, axis=1)
        recall[k] = np.mean(
            [
                shortest(t) @ shortest(s) / (len(t) // 3)
                for t, s in zip(y, p, strict=True)
            ]
        )
    return mse, recall


def specificity(x, y):
    """Unfitted correspondence, removing the end means and each donor's level."""
    a, b = (center(t) - center(t).mean(0) for t in (x, y))
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if scale == 0:
        raise ValueError("No residual variation")
    value = np.sum(a * b) / scale
    donor = np.array(
        [np.sum(a[list(order)] * b) / scale for order in permutations(range(len(x)))]
    )
    rng = np.random.default_rng(53120)
    shuffled = np.array(
        [np.sum(a[:, rng.permutation(a.shape[1])] * b) / scale for _ in range(4999)]
    )
    return {
        "correlation": value,
        "donor_p": np.mean(donor >= value - 1e-12),
        "arm_p": (1 + int(np.sum(shuffled >= value - 1e-12))) / 5000,
    }


def gain(a, b):
    return 100 * (1 - np.mean(a, axis=-1) / np.mean(b, axis=-1))


def compare(mse):
    n = len(mse["linear"])
    samples = np.array(list(product(range(n), repeat=n)))
    out = {}
    for k in mse:
        if k == "matched":
            continue
        a, b = mse["matched"], mse[k]
        out[k] = {
            "gain": gain(a, b),
            "paired": np.percentile(gain(a[samples], b[samples]), [2.5, 97.5]).tolist(),
            "wins": int((a < b).sum()),
        }
    return out


def percentiles(reference, values):
    delta = values[:, None] - reference[None, :]
    return ((delta > 0) + 0.5 * (delta == 0)).mean(axis=1)


def consensus(maps):
    """Preserve exact ties by summing integer half-ranks before dividing."""
    n = len(maps)
    return np.rint(maps * (2 * n)).sum(axis=1) / (2 * n * maps.shape[1])


def rank_paths(features, y, train, test, quadratic):
    """Fit strictly on training orders even when given a full ranking."""
    u = features[train]
    scale = u.std(0)
    a = (features - u.mean(0)) / np.where(scale > 1e-12, scale, 1)
    if quadratic:
        i, j = np.triu_indices(a.shape[1])
        a = np.c_[a, a[:, i] * a[:, j]]
    a -= a[train].mean(0)
    labels = percentiles(y[train], y[train]) - 0.5
    u, s, vt = np.linalg.svd(a[train], full_matrices=False)
    w = (s * (u.T @ labels))[None, :] / (s * s + len(train) * PENALTIES[:, None])
    return np.clip(0.5 + w @ vt @ a[test].T, 0, 1)


def rank_forecast(features, y, chrom, quadratic):
    """Nested chromosome validation, scoring on the percentile scale."""
    out = np.empty(len(y))
    for k in np.unique(chrom):
        train = np.flatnonzero(chrom != k)
        test = np.flatnonzero(chrom == k)
        errors = np.zeros(len(PENALTIES))
        for other in np.unique(chrom[train]):
            tr = train[chrom[train] != other]
            te = train[chrom[train] == other]
            labels = percentiles(y[tr], y[te])
            errors += np.sum(
                (rank_paths(features, y, tr, te, quadratic) - labels) ** 2, axis=1
            )
        out[test] = rank_paths(features, y, train, test, quadratic)[np.argmin(errors)]
    return out


def end_forecasts(anatomy, ranks, y, ids):
    """Indices 0/1 are chromosome 1 p/q, continuing in chromosomal order."""
    n = len(y)
    if (
        len(set(ids)) != n
        or len(set(ids // 2)) < 4
        or ranks.shape != (n, 2)
        or anatomy.shape != (n, 3)
        or not np.isfinite(np.c_[anatomy, ranks, y]).all()
    ):
        raise ValueError("Incompatible arm metadata")
    chrom = ids // 2
    maps = np.stack([percentiles(r, r) for r in ranks.T], axis=1)
    fixed = consensus(maps)
    target = np.zeros(n)
    for k in np.unique(chrom):
        target[chrom == k] = percentiles(y[chrom != k], y[chrom == k])
    preds = {
        "flat": np.full(n, 0.5),
        "GA4K": maps[:, 0],
        "Karimian": maps[:, 1],
        "fixed": fixed,
    }
    for key, X in (
        ("anatomy", anatomy),
        ("linked", np.c_[anatomy, fixed]),
        ("both", np.c_[anatomy, maps]),
    ):
        for degree in (False, True):
            preds[key + ("_quadratic" if degree else "")] = rank_forecast(
                X, y, chrom, degree
            )
    return target, preds
