"""Research observation model for linked RNA panels. No inferred enzyme or error rates."""

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

GROWTH = ["BIRC5", "AURKA", "CCNB1", "TOP2A", "CCNA2", "CDK2", "CDC20", "FOXM1"]
ENDS = ["DKC1", "ACD", "ATRX", "DAXX"]
STRESS = ["BLM", "FANCM", "BRCA1"]
EXTRA = ["ALK", "LDHA", "CD3D", "CD8A", "CD68", "CD163"]
DIRECT = ["TERT", "POLD1", "POLE"]
PANEL = ENDS + STRESS


def clinical(x):
    age, stage, amp = x[:, :3].T
    return np.column_stack(
        [
            np.log1p(age),
            age >= 548,
            *(stage == k for k in (2, 3, 4, 5)),
            amp,
            (stage == 4) * (age >= 548),
        ]
    )


def expressed(g, keys):
    return np.column_stack([g[k] for k in keys])


def link(block):
    if block.ndim != 2 or block.shape[1] != 7:
        raise ValueError("expected two named RNA blocks")
    stress = block[:, 4:].mean(1)
    return np.column_stack(
        [block, block[:, :2].mean(1) * stress, block[:, 2:4].mean(1) * stress]
    )


def designs(x, g):
    base = clinical(x)
    division = expressed(g, GROWTH)
    avg = division.mean(1)
    grow = np.column_stack([base, division, avg * avg, avg * x[:, 2]])
    other = np.column_stack([grow, expressed(g, EXTRA)])
    block = expressed(g, PANEL)
    return {
        "clinical": base,
        "growth": grow,
        "ends": np.column_stack([grow, block[:, :4]]),
        "stress": np.column_stack([grow, block[:, 4:]]),
        "add": np.column_stack([grow, block]),
        "linked": np.column_stack([grow, link(block)]),
        "expanded": other,
        "expanded_link": np.column_stack([other, link(block)]),
    }


def labels(x, days=1095):
    """Negative at horizon requires observation through it."""
    if not np.isfinite(days) or days <= 0 or x.ndim != 2 or x.shape[1] < 5:
        raise ValueError("bad horizon or data")
    valid = np.isfinite(x[:, :3]).all(1)
    t, event = x[:, 3:5].T
    known = (
        valid & np.isfinite(t) & np.isin(event, [0, 1]) & ((t >= days) | (event == 1))
    )
    return valid, known, ((t <= days) & (event == 1)).astype(float)


def fit(x, y, penalty=0.03):
    """IRLS on train-standardized inputs with unpenalized intercept. Return affine coefficients."""
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(penalty)
        or penalty <= 0
        or not 0 < y.mean() < 1
    ):
        raise ValueError("nonfinite design, invalid penalty or outcome")
    scale = x.std(0)
    scale[scale < 1e-12] = 1
    mean = x.mean(0)
    z = np.column_stack([np.ones(len(y)), (x - mean) / scale])
    b = np.zeros(z.shape[1])
    b[0] = np.log(y.mean() / (1 - y.mean()))
    lam = np.full(len(b), float(penalty) * len(y))
    lam[0] = 0
    for _ in range(60):
        p = expit(z @ b)
        grad = z.T @ (p - y) + lam * b
        if abs(grad).max() < 1e-9 * len(y):
            slope = b[1:] / scale
            return np.r_[b[0] - mean @ slope, slope]
        delta = np.linalg.solve((z.T * (p * (1 - p))) @ z + np.diag(lam), grad)
        b -= delta / max(1.0, abs(z @ delta).max() / 3.0)
    raise ArithmeticError("IRLS did not converge")


def predict(b, x):
    return expit(x @ b[1:] + b[0])


def metrics(y, p):
    if (
        not np.isfinite(p).all()
        or not ((p >= 0) & (p <= 1)).all()
        or not np.isin(y, [0, 1]).all()
        or y.shape != p.shape
    ):
        raise ValueError("probability or label")
    m = int(y.sum())
    n = len(y)
    q = p.clip(1e-15, 1 - 1e-15)
    return {
        "n": n,
        "events": m,
        "brier": np.mean((p - y) ** 2),
        "log_loss": -np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)),
        "auc": (rankdata(p) @ y - m * (m + 1) / 2) / (m * (n - m))
        if 0 < m < n
        else None,
        "predicted": p.mean(),
        "observed": y.mean(),
    }


def unknown_bounds(y, p, q, known):
    """Sharp additive Brier difference in favor of p, allowing either label on unknown outcomes."""
    observed = ((q - y) ** 2 - (p - y) ** 2)[known].sum()
    cases = np.array([((q - t) ** 2 - (p - t) ** 2)[~known] for t in (0, 1)])
    return [(observed + f(cases, axis=0).sum()) / len(y) for f in (np.min, np.max)]


def mask_weights(mean, sd, cov, start, count, ridge):
    """Ridge predict each of the last block's channels without itself.

    A block inverse gives all conditional fits at once. Convert from standardized
    training units back to the original assay units. Empty columns are allowed.
    """
    if (
        not np.isfinite(ridge)
        or ridge <= 0
        or count < 1
        or start < 0
        or start + count > len(mean)
    ):
        raise ValueError("invalid block")
    stop = start + count
    scale = np.where(sd > 1e-10, sd, 1.0)
    matrix = cov[:stop, :stop] / np.outer(scale[:stop], scale[:stop])
    precision = np.linalg.inv(matrix + ridge * np.eye(stop))
    w = -precision[:, start:] / precision.diagonal()[start:]
    np.fill_diagonal(w[start:, :], 0)
    w *= scale[None, start:stop] / scale[:stop, None]
    return mean[start:stop] - mean[:stop] @ w, w


def masked_system(controls, markers, ridge=0.1):
    """Seven single-channel refits. In each fit, its target has weight exactly zero."""
    if len(controls) != len(markers) or markers.shape[1] != 7:
        raise ValueError("unaligned")
    x = np.column_stack([controls, markers])
    m = x.mean(0)
    cov = (x - m).T @ (x - m) / len(x)
    d = np.sqrt(cov.diagonal())
    n = len(m) - 7
    full = mask_weights(m, d, cov, n, 7, ridge)
    intercept = np.empty(7)
    weights = np.zeros((n + 7, 7))
    for j, k in [(0, 4), (4, 7)]:
        ix = np.r_[0:n, n + j : n + k]
        intercept[j:k], weights[ix, j:k] = mask_weights(
            m[ix], d[ix], cov[np.ix_(ix, ix)], n, k - j, ridge
        )
    return (intercept, weights), full


def genome_kernel(x, z):
    """Normalized linear expression kernel on a shared set of measured genes."""
    if x.shape[1] == 0 or x.shape[1] != z.shape[1]:
        raise ValueError("empty or inconsistent panel")
    return (x @ x.T / x.shape[1], z @ x.T / x.shape[1])


def arm_fit(base, local, y, penalty, weight):
    """Give the target arm a separate shrinkage strength in a dual ridge fit."""
    from scipy.linalg import solve

    if not np.isfinite([penalty, weight]).all() or penalty <= 0 or weight < 0:
        raise ValueError("penalty or weight")
    gram = base[0] + weight * local[0]
    gram.flat[:: len(y) + 1] += penalty
    avg = y.mean(0)
    coeff = solve(gram, y - avg, assume_a="pos")
    return avg + (base[1] + weight * local[1]) @ coeff
