"""Predict an assay contrast between chromosome copies from a separate instrument."""

import numpy as np

TECH = [0, 1, 2, 3, 4]
SIMPLE = TECH + [5, 6]
RICH = SIMPLE + list(range(7, 14))
MODELS = {
    "technical": TECH,
    "slope": [6],
    "simple": SIMPLE,
    "distribution": RICH,
    "interruption": RICH + [14],
    "assembly": TECH + [15],
    "combined": RICH + [15],
    "all": RICH + [14, 15],
}
PENALTIES = (0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
OUTCOMES = ("span", "content", "distal")


def summarize(reads):
    """Columns are telomere span, whole length, flank, interruption, content, distal, assembly."""
    q25, q50, q75, q90 = np.quantile(reads, [0.25, 0.5, 0.75, 0.9], axis=0)
    x = np.r_[
        np.log1p(
            [len(reads), q50[1], q75[1], q50[2], q75[2], q50[0], q75[0], q25[0], q90[0]]
        ),
        [(reads[:, 0] >= t).mean() for t in (2000, 3000, 4000, 6000, 8000)],
        q50[3],
        np.log1p(q50[6]),
    ]
    return x, np.log1p(q75[[0, 4, 5]])


def pairs(data, minimum=5):
    """Return end contrasts and grouping indices. Preserve matching across all endpoints."""
    rows = []
    for j, (aa, bb, _) in enumerate(data):
        keys = sorted(
            k for k in aa.keys() & bb.keys() if min(len(aa[k]), len(bb[k])) >= minimum
        )
        kept = [k for k in keys if k[2] == 1 and (*k[:2], 2) in keys]
        if len(kept) < 3:
            continue
        for k in kept:
            h = (*k[:2], 2)
            x = summarize(aa[k])[0] - summarize(aa[h])[0]
            y = summarize(bb[k])[1] - summarize(bb[h])[1]
            rows.append((x, y, j, k[0]))
    if not rows:
        raise ValueError("no eligible pairs")
    return tuple(np.asarray(col) for col in zip(*rows, strict=True))


def weights(group):
    _, idx, n = np.unique(group, return_inverse=True, return_counts=True)
    return 1 / n[idx] / len(n)


def fit(x, y, g):
    """Weighted through-origin models, one coefficient matrix per candidate penalty."""
    wt = weights(g)
    sd = np.sqrt(wt @ (x * x))
    sd[sd < 1e-12] = 1
    z = x / sd
    gram = (z.T * wt) @ z
    rhs = (z.T * wt) @ y
    return np.stack(
        [
            np.linalg.pinv(gram + np.eye(len(sd)) * p, rcond=1e-10) @ rhs / sd[:, None]
            for p in PENALTIES
        ]
    )


def select(x, y, g):
    _, idx = np.unique(g, return_inverse=True)
    if len(np.unique(g)) < 3:
        raise ValueError("at least three training samples required")
    folds = idx % 5
    pred = np.empty((len(x), len(PENALTIES), y.shape[1]))
    for k in np.unique(folds):
        valid = folds == k
        co = fit(x[~valid], y[~valid], g[~valid])
        pred[valid] = np.einsum("nd,pdm->npm", x[valid], co)
    losses = np.einsum("n,npm->pm", weights(g), (pred - y[:, None, :]) ** 2)
    return np.column_stack(
        [a[:, i] for i, a in enumerate(fit(x, y, g)[losses.argmin(axis=0)])]
    )


def forecast(development, target=None):
    """A separate panel gets one locked fit. Within panel each sample is excluded."""
    x, y, g, _ = development
    xx = x if target is None else target[0]
    outputs = {
        "zero": np.zeros((len(xx), y.shape[1])),
        "identity": np.repeat(xx[:, [6]], y.shape[1], axis=1),
    }
    for key, cols in MODELS.items():
        if target is None:
            pred = np.empty_like(y)
            for group in np.unique(g):
                v = g == group
                pred[v] = x[v][:, cols] @ select(x[~v][:, cols], y[~v], g[~v])
        else:
            pred = xx[:, cols] @ select(x[:, cols], y, g)
        outputs[key] = pred
    return outputs


def means(values, g):
    return np.array([values[g == k].mean(axis=0) for k in np.unique(g)])


def compare(y, pred, control, g, chrom, draw):
    e = means((pred - y) ** 2, g)
    b = means((control - y) ** 2, g)
    if (b <= 0).any():
        raise ValueError("degenerate reference")
    a = np.array(
        [
            1
            - weights(g[chrom != c])
            @ ((pred[chrom != c] - y[chrom != c]) ** 2)
            / (weights(g[chrom != c]) @ ((control[chrom != c] - y[chrom != c]) ** 2))
            for c in np.unique(chrom)
        ]
    )
    return {
        "gain": 1 - e.mean() / b.mean(),
        "interval": np.quantile(1 - (draw @ e) / (draw @ b), [0.025, 0.975]),
        "better": int((e < b).sum()),
        "omit_chromosome": [a.min(), a.max()],
    }


def report(y, pred, g, chrom):
    n = len(np.unique(g))
    draw = np.random.default_rng(390).multinomial(n, np.ones(n) / n, 10000)
    results = {}
    for name, value in pred.items():
        ok = (y != 0) & (value != 0)
        rate = (
            means((np.sign(y[ok]) == np.sign(value[ok])).astype(float), g[ok])
            if ok.any()
            else None
        )
        results[name] = {
            "rmse": np.sqrt(weights(g) @ ((value - y) ** 2)),
            "sign": rate.mean() if rate is not None else None,
            "sign_interval": np.quantile(draw @ rate / n, [0.025, 0.975])
            if rate is not None and len(rate) == n
            else None,
            "non_ties": int(ok.sum()),
            "random_swap_rmse": np.sqrt(weights(g) @ (value**2 + y**2)),
        }
    gains = {
        model + "_vs_" + control: compare(y, pred[model], pred[control], g, chrom, draw)
        for model, control in [
            ("identity", "zero"),
            ("slope", "zero"),
            ("slope", "technical"),
            ("slope", "assembly"),
            ("simple", "zero"),
            ("simple", "technical"),
            ("distribution", "technical"),
            ("distribution", "zero"),
            ("distribution", "simple"),
            ("distribution", "slope"),
            ("interruption", "distribution"),
            ("combined", "assembly"),
            ("all", "combined"),
        ]
    }
    return {"scores": results, "comparisons": gains}
