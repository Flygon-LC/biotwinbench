"""Offset model for observed repeat spans, with sample-wise nested refits."""

import numpy as np

PENALTIES = (0.01, 0.1, 1.0, 10.0)


def equal_groups(group):
    """One unit of weight per sample split evenly among its ends."""
    ids, counts = np.unique(group, return_counts=True)
    return (ids[:, None] == group) / counts[:, None]


def paths(x, y, group, other):
    """Return validation predictions for every response and ridge penalty."""
    if y.ndim != 2 or not len(x) or not len(x) == len(y) == len(group):
        raise ValueError("Misaligned data")
    w = equal_groups(group).mean(axis=0)
    center = w @ x
    offset = w @ y
    std = np.sqrt(w @ ((x - center) ** 2))
    std[std < 1e-10] = 1
    z = (x - center) / std
    gram = z.T @ (w[:, None] * z)
    cov = z.T @ (w[:, None] * (y - offset))
    betas = np.linalg.solve(
        gram + np.array(PENALTIES)[:, None, None] * np.eye(x.shape[1]),
        np.broadcast_to(cov, (len(PENALTIES), *cov.shape)),
    )
    out = (other - center) / std @ betas + offset
    return np.concatenate([out, np.broadcast_to(offset, (1, len(other), y.shape[1]))])


def fit_predict(x, y, group, other):
    inner = []
    for held in np.unique(group):
        test = group == held
        fitted = paths(x[~test], y[~test], group[~test], x[test])
        inner.append(np.mean((fitted - y[test]) ** 2, axis=1))
    losses = np.mean(inner, axis=0)
    # Reverse to prefer more shrinkage in an exact tie.
    choice = len(PENALTIES) - np.argmin(losses[::-1], axis=0)
    pred = paths(x, y, group, other)
    return pred[choice, :, np.arange(y.shape[1])].T


def predict(data, target="target", block=False):
    y, g, d, c = [data[k] for k in (target, "group", "distance", "chrom")]
    t = data["tech"]
    if t.shape != (len(y), 3) or len(np.unique(g)) < 4 or not np.isfinite(t).all():
        raise ValueError("Check input group count and predictors")
    sensor = np.column_stack((t, data["ont"], data["assembly"]))
    replies = np.column_stack((y, y - d))
    if not np.isfinite(sensor).all() or not np.isfinite(replies).all():
        raise ValueError("Nonfinite comparison")
    out = {"zero": np.zeros(len(y)), "distance": d}
    for name in ["mean", "tech", "sensor"] if target == "target" else ["mean"]:
        for extra in ["", "_offset", "_free"]:
            out[name + extra] = np.full(len(y), np.nan)
    for group in np.unique(g):
        test = g == group
        train = ~test
        if block:
            train &= ~np.isin(g, np.unique(g[np.isin(c, c[test])]))
        if len(np.unique(g[train])) < 3:
            raise ValueError("Insufficient groups for nested training")
        avg = equal_groups(g[train]).mean(0) @ replies[train]
        out["mean"][test] = avg[0]
        out["mean_offset"][test] = avg[1] + d[test]
        for name, x in (
            [("mean", t[:, :0]), ("tech", t), ("sensor", sensor)]
            if target == "target"
            else [("mean", t[:, :0])]
        ):
            if x.shape[1]:
                base, adjusted = fit_predict(
                    x[train], replies[train], g[train], x[test]
                ).T
                out[name][test] = base
                out[name + "_offset"][test] = adjusted + d[test]
            ext = np.column_stack((x, d))
            out[name + "_free"][test] = fit_predict(
                ext[train], y[train, None], g[train], ext[test]
            )[:, 0]
    return out


def summarize(values, draws):
    """Paired percentile summary of sample means."""
    return [np.mean(values), *np.percentile(draws @ values, [2.5, 97.5]).tolist()]


def gain(ref, test, draws):
    """MSE reduction relative to ref, including paired sample draws."""
    return [
        100 * (1 - test.mean() / ref.mean()),
        *np.percentile(
            100 * (1 - (draws @ test) / (draws @ ref)), [2.5, 97.5]
        ).tolist(),
    ]


def compare(data, target="target", block=False):
    y = data[target]
    w = equal_groups(data["group"])
    n = len(w)
    draws = np.random.default_rng(532408).multinomial(n, np.ones(n) / n, size=10000) / n
    effects = {
        key: summarize(w @ v, draws)
        for key, v in {
            "gap": y,
            "positive": (y > 0),
            "ties": (y == 0),
            "minus_spacing": y - data["distance"],
            "minus_width": y - data["width"],
            "spacing": data["distance"],
            "width": data["width"],
            "same_direction": np.sign(y) == np.sign(data["ont"]),
        }.items()
    }
    profile = {
        "pairs": len(y),
        "samples": n,
        "chromosomes": len(np.unique(data["chrom"])),
        "median_bp": np.median(y),
        "positive_count": int((y > 0).sum()),
        "effects": effects,
    }
    if n < 8:
        return profile
    predictions = predict(data, target, block)
    loss = {k: w @ ((y - v) ** 2) for k, v in predictions.items()}
    profile["rmse"] = {k: np.sqrt(v.mean()) for k, v in loss.items()}
    profile["mae"] = {k: np.mean(w @ abs(y - v)) for k, v in predictions.items()}
    comparisons = {"distance": "zero", "mean": "zero"}
    comparisons.update(
        {
            name + suffix: name
            for name in ("mean", "tech", "sensor")
            if name in predictions
            for suffix in ("_offset", "_free")
        }
    )
    profile["gain"] = {
        k: gain(loss[ref], loss[k], draws) for k, ref in comparisons.items()
    }
    return profile
