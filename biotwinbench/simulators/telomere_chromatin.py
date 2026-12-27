"""Predict a within-end difference on another instrument. Inputs are assay summaries."""

from dataclasses import dataclass

import numpy as np

TECH = list(range(5))
COMP = TECH + [5, 6, 7]
GLOBAL = COMP + [8]
ORACLE = GLOBAL + [12, 13, 14, 15]
MODELS = {
    "technical": TECH,
    "composition": COMP,
    "global": GLOBAL,
    "linked": GLOBAL + [9],
    "reversed": GLOBAL + [10],
    "shifted": GLOBAL + [11],
    "whole": [8],
    "local": [9],
    "oracle": ORACLE,
    "augmented": ORACLE + [9],
}
PENALTIES = np.array([0.0001, 0.01, 0.1, 1.0, 10.0, 100.0])


@dataclass
class Panel:
    x: np.ndarray
    y: np.ndarray
    sample: np.ndarray
    end: np.ndarray
    chromosome: np.ndarray


def describe(source, target):
    focal = np.median(source[:, :, 0], axis=0)
    metrics = np.log1p(np.r_[len(source), np.median(source[:, 0, 4:8], axis=0)])
    oracle = (
        np.mean(target[:, :, 3:7], axis=0) if target.ndim == 3 else np.zeros((4, 4))
    )
    summary = np.column_stack(
        [
            np.tile(metrics, (4, 1)),
            np.mean(source[:, :, 1:4], axis=0),
            np.full(4, focal.mean()),
            focal,
            focal[::-1],
            np.roll(focal, -1),
            oracle,
        ]
    )
    if source.shape[2] == 8:
        return summary
    order = source[:, :, 8:].mean(0)
    return np.column_stack(
        [
            summary,
            order,
            np.roll(order[:, 16:], 1, axis=0),
            np.roll(order[:, :16], 1, axis=0),
        ]
    )


def pairs(data, minimum=5, target=0, external=False):
    rows = []
    for sample, (a, b) in enumerate(data):
        tmp = []
        for chrom, arm, hap in sorted(a):
            if hap != 1:
                continue
            keys = [(chrom, arm, i) for i in (1, 2)]
            if any(
                len(table.get(key, ())) < minimum for table in (a, b) for key in keys
            ):
                continue
            source, other = keys
            x = describe(a[source], b[source]) - describe(a[other], b[other])
            values = [b[k] if external else b[k][:, :, target] for k in keys]
            ok = np.logical_and.reduce([np.isfinite(v).sum(0) >= 3 for v in values])
            if not ok.any():
                continue
            y = np.nanmean(values[0][:, ok], axis=0) - np.nanmean(
                values[1][:, ok], axis=0
            )
            tmp.append((x[ok], y, sample, chrom))
        if len(tmp) >= 3:
            rows.extend(tmp)
    if not rows:
        raise ValueError("No eligible samples")
    sizes = [len(r[1]) for r in rows]
    a, b, c, d = zip(*rows)
    return Panel(
        np.vstack(a),
        np.concatenate(b),
        np.repeat(c, sizes),
        np.repeat(np.arange(len(rows)), sizes),
        np.repeat(d, sizes),
    )


def groups(keys):
    labels, inv, n = np.unique(keys, return_inverse=True, return_counts=True)
    return labels, inv, n[inv]


def moments(panel, limit=None):
    # Sum window-averaged end moments by sample and chromosome.
    z = np.column_stack([panel.x[:, :limit], panel.y])
    _, s, _ = groups(panel.sample)
    _, c, _ = groups(panel.chromosome)
    _, _, n = groups(panel.end)
    block = np.zeros((s.max() + 1, c.max() + 1, z.shape[1], z.shape[1]))
    count = np.zeros(block.shape[:2])
    np.add.at(block, (s, c), z[:, :, None] * z[:, None, :] / n[:, None, None])
    np.add.at(count, (s, c), 1 / n)
    return block, count, s, c


def candidates(m, cols):
    """Train-only RMS, zero intercept. Final column is the outcome."""
    cov = m[..., cols, :][..., :, cols]
    sd = np.sqrt(np.maximum(1e-18, np.diagonal(cov, axis1=-2, axis2=-1)))
    gram = cov / sd[..., None, :] / sd[..., None]
    rhs = m[..., cols, -1] / sd
    mat = gram[..., None, :, :] + PENALTIES[:, None, None] * np.eye(len(cols))
    return np.linalg.solve(mat, rhs[..., None, :, None])[..., 0] / sd[..., None, :]


def fit(train, cols):
    """Select penalty with balanced folds of training samples only."""
    folds = np.arange(len(train)) % min(4, len(train))
    val = np.array([train[folds == i].sum(axis=0) for i in np.unique(folds)])
    inner = (train.sum(0) - val) / (len(train) - np.bincount(folds))[:, None, None]
    k = candidates(inner, cols)
    residual = np.concatenate([k, -np.ones(k.shape[:-1] + (1,))], axis=-1)
    loss = np.einsum(
        "fpi,fij,fpj->p", residual, val[:, cols + [-1]][:, :, cols + [-1]], residual
    )
    return candidates(train.mean(0), cols)[loss.argmin()]


def predict(panel, double=False, models=MODELS):
    block, count, s, c = moments(panel, 16)
    out = {key: np.full(len(s), np.nan) for key in models}
    out["zero"] = np.zeros(len(s))
    for j in range(count.shape[1]) if double else [-1]:
        keep = np.arange(count.shape[1]) != j
        n = count[:, keep].sum(axis=1)
        train = block[:, keep].sum(axis=1) / np.maximum(n, 1)[:, None, None]
        mask = (c == j) if double else np.ones(len(s), bool)
        for i in np.unique(s[mask]):
            test = (s == i) & mask
            available = train[(np.arange(len(n)) != i) & (n > 0)]
            if len(available) < 3:
                raise ValueError("Insufficient training samples")
            for name, cols in models.items():
                out[name][test] = panel.x[test][:, cols] @ fit(available, cols)
    if "linked" in out:
        out["swapped"] = -out["linked"]
    if not all(np.isfinite(t).all() for t in out.values()):
        raise ValueError("Missing result")
    return out


def pooled(panel):
    block, count, _, _ = moments(panel, 16)
    train = block.sum(1) / count.sum(1)[:, None, None]
    return {k: float(fit(train, MODELS[k])[0]) for k in ("local", "whole")}
