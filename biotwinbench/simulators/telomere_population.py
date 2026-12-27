"""Compare site-level study summaries across populations. No individual estimates."""

from math import factorial

import numpy as np


def ranks(x):
    x = np.asarray(x)
    return (
        np.sum(x[..., None, :] < x[..., :, None], axis=-1)
        + 0.5 * np.sum(x[..., None, :] == x[..., :, None], axis=-1)
        + 0.5
    )


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    u, v = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    denom = np.sqrt((u * u).sum(-1) * (v * v).sum(-1))
    if np.any(denom == 0):
        raise ValueError("Constant site rank")
    return (u * v).sum(-1) / denom


def exact(x, y):
    """Count labelled permutations at most as far apart in squared midranks.

    Polynomial coefficients are packed in a Python int, with enough bits to
    hold n! per distance. Distances are integral for twice the midranks.
    """
    n = len(x)
    if not 2 <= n <= 14 or np.shape(y) != (n,) or np.shape(x) != (n,):
        raise ValueError("Expected two panels of 2 to 14 sites")
    a, b = 2 * ranks(x), 2 * ranks(y)
    d = int(np.sum((a - b) ** 2))
    total = factorial(n)
    bits = total.bit_length()
    limit = (1 << ((d + 1) * bits)) - 1
    dp = {0: 1}
    dist = ((np.sort(a)[:, None] - b) ** 2).astype(int).tolist()
    for row in dist:
        next_ = {}
        for mask, poly in dp.items():
            unused = ((1 << n) - 1) ^ mask
            while unused:
                bit = unused & -unused
                unused -= bit
                value = (poly << (bits * row[bit.bit_length() - 1])) & limit
                if value:
                    next_[mask | bit] = next_.get(mask | bit, 0) + value
        dp = next_
    # base B digits sum to the packed integer mod (B-1), as n! < B-1.
    num = dp[(1 << n) - 1] % ((1 << bits) - 1)
    return {"count": num, "total": total, "tail": num / total}


def shrink(x, se):
    w = se**-2
    q = np.sum(w * (x - np.average(x, weights=w)) ** 2)
    v = max(0, (q - len(x) + 1) / (w.sum() - (w * w).sum() / w.sum()))
    mean = np.average(x, weights=1 / (v + se**2))
    return mean + (x - mean) * v / (v + se**2)


def heldout(x, y, penalty):
    """Fit on all other sites. Each row represents one cancer type."""
    n = len(y)
    pred = []
    slopes = []
    for i in range(n):
        keep = np.arange(n) != i
        mean = x[keep].mean(0)
        sd = x[keep].std(0)
        z = (x - mean) / np.where(sd > 1e-10, sd, 1.0)
        a = z[keep]
        b = y[keep]
        beta = np.linalg.solve(
            a.T @ a + (n - 1) * penalty * np.eye(a.shape[1]), a.T @ (b - b.mean())
        )
        pred.append(b.mean() + z[i] @ beta)
        if beta.size:
            slopes.append(beta[-1])
    return np.array(pred), slopes


def score(x, y, controls, penalty=0.1):
    fits = {}
    losses = {}
    for name, a in (
        ("mean", controls[:, :0]),
        ("source", x[:, None]),
        ("adjusted", controls),
        ("both", np.c_[controls, x]),
    ):
        pred, slope = heldout(a, y, penalty)
        losses[name] = np.mean((pred - y) ** 2)
        if name in ("source", "both"):
            fits[name] = min(slope)
    losses["zero"] = np.mean(y * y)

    def delta(k, b):
        return 100 * (1 - losses[k] / losses[b])

    return {
        "mean": delta("source", "mean"),
        "adjusted": delta("both", "adjusted"),
        "zero": delta("source", "zero"),
        "slopes": fits,
        "mse": losses,
    }


def sensitivity(x, y, a, b, corr):
    rng = np.random.default_rng(451)

    def sim(v, s):
        noise = np.sqrt(1 - corr) * rng.standard_normal((10000, len(v))) + np.sqrt(
            corr
        ) * rng.standard_normal((10000, 1))
        return v + noise * s

    z = spearman(sim(x, a), sim(y, b))
    return np.quantile(z, [0.025, 0.5, 0.975]).tolist()
