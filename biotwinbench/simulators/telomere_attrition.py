"""Retrospective chromosome-level forecasts. Match each end to external timing."""

import numpy as np

from .telomere_timing import GRID, grid

EARLY = np.array([66.2, 68.7, 71.4, 85.0])
COLUMNS = {
    "time": [0],
    "length": [1],
    "length_time": [1, 0],
    "basic": [1, 2, 3],
    "basic_time": [1, 2, 3, 0],
    "rich": [1, 2, 3, 4, 5, 6],
    "rich_time": [1, 2, 3, 4, 5, 6, 0],
    "interaction": [1, 2, 3, 4, 5, 6, 0, 7],
}
CONTROL = {
    "time": "shared",
    "length_time": "length",
    "basic_time": "basic",
    "rich_time": "rich",
    "interaction": "rich_time",
}


def rate(y):
    if len(y) != len(EARLY):
        raise ValueError("Expected four early stages")
    t = EARLY - EARLY.mean()
    return -t @ y / (t @ t)


def design(seq, external, timing, metric=1, other=None):
    if seq.shape != (4, len(external), 5):
        raise ValueError("Use only the four development summaries")
    t = seq[-1]
    v = t[:, metric] if other is None else other[:, 1]
    depth = t[:, 0] if other is None else other[:, 0]
    initial = seq[0, :, metric]
    if other is None:
        return np.column_stack(
            [timing, external, v, np.log(depth), initial, t[:, 3], t[:, 4]]
        )
    # No sequencing-derived feature on the target arm in the optical forecast.
    return np.column_stack([timing, external, v, np.log(np.maximum(depth, 1))])


def fit(x, y, t, cols):
    if 7 in cols:
        a = x[:, 0].mean()
        b = x[:, 2].mean()
        x = np.column_stack([x, (x[:, 0] - a) * (x[:, 2] - b)])
        t = np.column_stack([t, (t[:, 0] - a) * (t[:, 2] - b)])
    return grid(x[:, cols], y, t[:, cols])


def solve(x, y, train, cols):
    inner = np.arange(len(x)) // 2
    loss = np.zeros(len(GRID))
    for j in np.unique(inner[train]):
        keep = train & (inner != j)
        valid = inner == j
        estimates = fit(x[keep], y[keep], x[valid], cols)
        loss += np.sum((y[valid, None] - estimates) ** 2, axis=0)
    return loss.argmin()


def predict(seq, external, timing, other=None, metric=1):
    x = design(seq, external, timing, metric)
    y = rate(seq[:, :, metric])
    target = x if other is None else design(seq, external, timing, metric, other)
    models = {k: v for k, v in COLUMNS.items() if other is None or max(v) <= 3}
    identity = np.arange(len(x)) // 2
    results = {"repeat": np.zeros(len(y)), "shared": y.copy(), "proportional": y.copy()}
    if other is None:
        results["individual"] = y.copy()
    for j in np.unique(identity):
        test = identity == j
        train = ~test
        results["shared"][test] = y[train].mean()
        results["proportional"][test] = (
            external[test] * y[train].sum() / external[train].sum()
        )
        t = target[test].copy()
        wrong = t.copy()
        wrong[:, 0] = wrong[::-1, 0].copy()
        for key, cols in models.items():
            i = solve(x, y, train, cols)
            p = fit(x[train], y[train], np.vstack([t, wrong]), cols)[:, i]
            results.setdefault(key, np.zeros(len(y)))[test] = p[:2]
            if 0 in cols:
                results.setdefault(key + "_swap", np.zeros(len(y)))[test] = p[2:]
    return results


def anchors(early, times, elapsed, history=None):
    """Later length predictions in kb. A missing optical end receives no forecast."""
    rates = rate(early[:, :, 1])
    optical = history is not None
    if optical and history.shape != (2, len(rates), 2):
        raise ValueError("Expected two optical visits")
    past = history if optical else early
    counts = past[:, :, 0]
    lengths = past[:, :, 1]
    present = np.all(counts > 0, axis=0)
    ids = np.arange(len(rates)) // 2
    lags = np.array([28.0, 0.0]) if optical else EARLY[-1] - EARLY
    dt = np.asarray(elapsed)[:, None]
    results = {}

    def put(name, z):
        results.setdefault(name, np.full((len(dt), len(ids)), np.nan))[:, test] = z

    for j in np.unique(ids):
        train = ids != j
        test = (~train) & present
        if not test.any():
            continue
        r = rates[train].mean()
        origin = lengths[-1, test]
        aligned = lengths[:, test] - r * lags[:, None]
        put("shared", origin - r * dt)
        put("repeat", origin + 0 * dt)
        put("equal", aligned.mean(0) - r * dt)
        put("last_two", aligned[-2:].mean(0) - r * dt)
        put(
            "depth",
            (aligned * counts[:, test]).sum(0) / counts[:, test].sum(0) - r * dt,
        )
        norm = lengths[-1, train & present].mean()
        put("proportional_local", origin * (1 - r * dt / norm))
        if test.sum() == 2:
            put("swapped", origin - origin[::-1] * r * dt / norm)
        for name, t in times.items():
            a = t[train] - t[train].mean()
            slope = a @ rates[train] / (a @ a)
            put(name, origin - dt * (r + slope * (t[test] - t[train].mean())))
        if optical:
            continue
        v = early[:, :, 3] ** 2 / counts
        projected = lengths[:, train] - r * lags[:, None]
        excess = max(0.0, projected.var(0, ddof=1).mean() - v[:, train].mean())
        for k, offset in [("sampling", 0), ("pooled", excess)]:
            w = 1 / np.maximum(1e-10, v[:, test] + offset)
            put(k, (aligned * w).sum(0) / w.sum(0) - r * dt)
        put("fit_trend", lengths[:, test].mean(0) - rates[test] * (dt + lags.mean()))
    return results


def separate(early, origin, first, other, elapsed, mask):
    """Use measurements disjoint from the start and finish to predict loss."""
    y = rate(early[:, :, 1])
    group = np.arange(len(y)) // 2
    dt = np.asarray(elapsed)[:, None]
    out = {
        k: np.zeros(len(y))
        for k in ["shared", "latest", "first", "other", "linear", "coefficient"]
    }
    for j in np.unique(group[mask]):
        tr = group != j
        test = (~tr) & mask
        common = y[tr].mean()
        out["shared"][test] = common
        for k, v in [("latest", origin), ("first", first), ("other", other)]:
            scale = common / v[tr & (v > 0)].mean()
            out[k][test] = scale * v[test]
            if k == "latest":
                out["coefficient"][test] = scale
        z = early[0, tr, 1]
        centered = z - z.mean()
        slope = centered @ y[tr] / (centered @ centered)
        out["linear"][test] = common + slope * (first[test] - z.mean())
    return {k: (dt * v)[:, mask] for k, v in out.items()}


def refits(early, history=None):
    y = rate(early[:, :, 1])
    ids = np.arange(len(y)) // 2
    if history is not None and history.shape != (2, len(y), 2):
        raise ValueError("Expected two visits")
    data = early if history is None else history
    gap = EARLY[-1] - EARLY[0] if history is None else 28.0
    initial = data[0, :, 1]
    latest = data[-1, :, 1]
    present = (initial > 0) & (latest > 0)
    preds = {
        k: np.zeros(len(y))
        for k in ("shared", "latest", "first", "linear", "zero", "center", "transfer")
    }

    def slope(v, z):
        centered = v - v.mean()
        return centered @ z / (centered @ centered)

    for j in np.unique(ids[present]):
        train = ids != j
        keep = present & train
        test = present & (~train)
        x = initial[keep]
        loss = (x - latest[keep]) / gap
        a = slope(x, loss)
        r = y[train].mean()
        scale = latest[train & (latest > 0)].mean()
        start = latest[test]
        preds["shared"][test] = r
        preds["latest"][test] = r * start / scale
        preds["first"][test] = r * initial[test] / initial[train & (initial > 0)].mean()
        preds["linear"][test] = loss.mean() + a * (start - x.mean())
        preds["zero"][test] = start * (x @ loss) / (x @ x)
        preds["center"][test] = r + a * (start - scale)
        b = slope(
            early[0, train, 1],
            (early[0, train, 1] - early[-1, train, 1]) / (EARLY[-1] - EARLY[0]),
        )
        preds["transfer"][test] = r + b * (start - scale)
    return preds
