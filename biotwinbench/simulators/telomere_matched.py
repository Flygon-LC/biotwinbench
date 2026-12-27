"""End-specific deviations from a donor-excluded chromosome map."""

import numpy as np

PENALTIES = np.array([1e-5, 0.0003, 0.003, 0.03, 0.3, 3.0, 30.0])


def center(a, mask):
    v = np.where(mask, a, 0.0)
    n = mask.sum(axis=-1, keepdims=True)
    if np.any(n < 2):
        raise ValueError("Insufficient chromosome ends")
    return np.where(mask, v - v.sum(axis=-1, keepdims=True) / n, 0.0)


def deviations(x, y, n, mask):
    """All predictions are for centered profiles, not absolute lengths."""
    if np.any(mask & ((n <= 0) | ~np.isfinite(x + y + n))):
        raise ValueError("Invalid profile")
    count = (mask.sum(0) - mask).clip(min=1)

    def atlas(z):
        z = center(z, mask)
        return center((z.sum(0) - z) / count, mask)

    return atlas(y), center((center(x, mask) - atlas(x)) * n / (n + 10), mask)


def slope(x, y, n, mask):
    base, dx = deviations(x, y, n, mask)
    w = 1.0 / mask.sum(1)
    return float(w @ ((center(y, mask) - base) * dx).sum(1) / (w @ (dx**2).sum(1)))


def end_design(mask):
    codes = np.broadcast_to(
        np.eye(mask.shape[1]), (len(mask), mask.shape[1], mask.shape[1])
    )
    return center(codes, mask[:, None, :])


def features(x, n, mask, labels):
    """Donor-centered designs, fitted without intercept on relative log lengths."""
    x = center(x, mask)
    ids = {key: i for i, key in enumerate(labels)}
    other = [ids.get(key[:-1] + ("p" if key[-1] == "q" else "q"), -1) for key in labels]
    ok = mask[:, other] & (np.asarray(other) >= 0)
    paired = np.where(ok, x[:, other], 0.0)
    logn = center(np.log(np.maximum(n, 1)), mask)
    block = np.stack([logn, paired, ok, x, x * x, x * logn], axis=1)
    return np.concatenate(
        [end_design(mask), center(block, mask[:, None, :])], axis=1
    ).transpose(0, 2, 1)


def regress(z, y, mask):
    """Use sufficient statistics. Cache each nested training fold once."""
    w = (mask / mask.sum(1, keepdims=True))[:, :, None]
    xx = z.transpose(0, 2, 1) @ (w * z)
    xy = (w * z * y[:, :, None]).sum(1)

    def path(test):
        use = np.ones(len(y), bool)
        use[test] = False
        a = xx[use].mean(0)
        b = xy[use].mean(0)
        scale = np.sqrt(np.diag(a).clip(min=1e-14))
        values, basis = np.linalg.eigh(a / np.outer(scale, scale))
        path = ((b / scale) @ basis) / (values + PENALTIES[:, None])
        return (path @ basis.T) / scale

    loss = np.zeros((len(y), len(PENALTIES)))
    for i in range(len(y)):
        for j in range(i):
            beta = path([i, j])
            for out, val in ((i, j), (j, i)):
                loss[out] += ((beta @ z[val].T - y[val]) ** 2).sum(1) / mask[val].sum()
    return np.stack([z[i] @ path([i])[np.argmin(row)] for i, row in enumerate(loss)])


def predict(profile, labels, multiplier):
    x, y, n, mask = profile
    base, dx = deviations(*profile)
    z = features(x, n, mask, labels)
    if len(x) < 4:
        raise ValueError("Need at least four pairs")
    result = {
        "zero": np.zeros_like(x),
        "copy": center(x, mask),
        "map": base,
        "matched": base + dx,
        "transfer": base + multiplier * dx,
    }
    for name, stop in (("opposite", -3), ("linear", -2), ("expanded", None)):
        result[name] = regress(z[:, :, :stop], center(y, mask), mask)
    return result


def alignment(x, y, n, mask):
    """Entry i,j contributes to held-out pair i's alignment with training pair j."""
    delta = center(y - x, mask)
    count = (mask.sum(0) - mask).clip(min=1)
    matrix = (delta / count) @ delta.T / mask.sum(1, keepdims=True)
    np.fill_diagonal(matrix, 0)
    return matrix


def refit(x, y, n, mask):
    source = deviations(y, x, n, mask)[0]
    dest, _ = deviations(x, y, n, mask)
    pred = {
        "source": source,
        "destination": dest,
        "halfway": (source + dest) / 2,
        "zero": 0 * dest,
    }
    scale = np.zeros(len(x))
    for i in range(len(x)):
        tx, ty, tn, tm = [np.delete(z, i, axis=0) for z in (x, y, n, mask)]
        u = deviations(ty, tx, tn, tm)[0]
        w = 1 / tm.sum(1)
        scale[i] = (w @ (center(ty, tm) * u).sum(1)) / (w @ (u**2).sum(1))
    pred["scale"] = source * scale[:, None]
    codes = end_design(mask).transpose(0, 2, 1)
    pred["source_fit"] = regress(codes, center(x, mask), mask)
    stack = np.concatenate([codes, codes], axis=1)
    both = np.concatenate([mask, mask], axis=1)
    targets = np.concatenate([center(x, mask), center(y, mask)], axis=1)
    paired = np.concatenate(
        [stack, np.concatenate([np.zeros_like(codes), codes], axis=1)], axis=2
    )
    for k, z in [("pooled_fit", stack), ("tissue_fit", paired)]:
        pred[k] = regress(z, targets, both)[:, mask.shape[1] :]
    return pred


def contrast_predict(x, y, groups):
    """Outer chromosome holdouts. Last column is log paternal/maternal length."""
    keys = np.unique(groups)
    pred = {k: np.zeros(len(y)) for k in ("zero", "mean", "depth", "same", "line")}
    pred["fixed"] = x[:, -1].copy()
    designs = {"depth": x[:, :-1], "same": np.column_stack([x, x[:, -1] ** 2])}

    pred.update(
        {name: nested(d, y[:, None], groups)[:, 0] for name, d in designs.items()}
    )
    for g in keys:
        test = groups == g
        pred["mean"][test] = y[~test].mean()
        a = np.column_stack([np.ones(len(y)), x[:, -1]])
        pred["line"][test] = (
            a[test] @ np.linalg.lstsq(a[~test], y[~test], rcond=None)[0]
        )
    return pred


def nested(d, y, groups):
    """Select the penalty by nested chromosome folds on all responses jointly."""
    keys = np.unique(groups)

    def fit(test):
        z = d[~test]
        mean = z.mean(0)
        scale = z.std(0).clip(min=1e-10)
        z = (z - mean) / scale
        response = y[~test]
        u, s, v = np.linalg.svd(z, full_matrices=False)
        factors = s / (s * s + PENALTIES[:, None] * len(z))
        scores = ((d[test] - mean) / scale) @ v.T
        path = scores[None, :, :] * factors[:, None, :]
        return response.mean(0) + path @ (u.T @ (response - response.mean(0)))

    losses = np.zeros((len(keys), len(PENALTIES)))
    for i, g in enumerate(keys):
        for j, h in enumerate(keys[:i]):
            use = (groups == g) | (groups == h)
            error = (fit(use) - y[use]) ** 2
            for a, b in [(i, h), (j, g)]:
                losses[a] += error[:, groups[use] == b].sum((1, 2))
    out = np.zeros_like(y)
    for g, row in zip(keys, losses, strict=True):
        test = groups == g
        out[test] = fit(test)[np.argmin(row)]
    return out


def shape_predict(z, src, y, groups):
    """Pairs of log quantile profiles. Predict without the test chromosome's target values."""
    mid = src.mean(1, keepdims=True)
    delta = src - mid
    result = {
        "fixed": src,
        "swapped": src[:, ::-1],
        "pooled": np.broadcast_to(mid, src.shape),
    }
    for k, f in [
        ("depth", z),
        ("opposite", np.concatenate([z, src[:, ::-1]], axis=2)),
        ("same", np.concatenate([z, src], axis=2)),
    ]:
        result[k] = nested(
            f.reshape(-1, f.shape[-1]), y.reshape(-1, y.shape[-1]), np.repeat(groups, 2)
        ).reshape(y.shape)
    for k in ("mean", "shrunk", "line"):
        result[k] = np.zeros_like(y)
    for g in np.unique(groups):
        test = groups == g
        a, b = src[~test], y[~test]
        result["mean"][test] = b.mean((0, 1))
        dx = delta[~test]
        beta = np.sum(dx * (b - b.mean(1, keepdims=True))) / max(np.sum(dx**2), 1e-15)
        result["shrunk"][test] = mid[test] + np.clip(beta, 0, 1) * delta[test]
        center_a = a - a.mean((0, 1))
        beta = (center_a * b).sum((0, 1)) / (center_a**2).sum((0, 1)).clip(min=1e-15)
        result["line"][test] = b.mean((0, 1)) + (src[test] - a.mean((0, 1))) * beta
    return result
