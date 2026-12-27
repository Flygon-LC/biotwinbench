"""Frozen assay link and comparison designs. No clinical outcomes or interventions."""

import numpy as np

from . import telomere_clinical as sim

OFFSET = -0.8133336885407485
SLOPE = 1.3944962346546679


def frozen(log_ratio):
    """Log2 tumor/matched normal telomere content. No target calibration."""
    x = np.asarray(log_ratio, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite log ratios")
    return sim.sigmoid(OFFSET + SLOPE * x)


def designs(table, extended):
    """Log ratio followed by 19 composition fractions for the extended model."""
    x = np.asarray(table, float)
    if x.ndim != 2 or x.shape[1] != (20 if extended else 1) or not np.isfinite(x).all():
        raise ValueError("Unexpected predictors")
    a = x[:, :1]
    out = {"amount": a, "square": np.c_[a, a * a]}
    if extended:
        r = x[:, 1:]
        if (r < 0).any() or not np.allclose(r.sum(axis=1), 1, atol=1e-7, rtol=0):
            raise ValueError("Expected a profile of fractions")
        out.update(profile=r, canonical=x[:, :2], joint=x)
    return out


def train(train_x, train_y, test_x, extended=False, penalty=0.05):
    left = designs(train_x, extended)
    right = designs(test_x, extended)
    weights = np.ones(len(train_y))
    predictions, models = {}, {}
    for k, features in left.items():
        lam = penalty if penalty is not None else sim.tune(features, train_y, weights)
        fit = sim.fit(features, train_y, weights, lam)
        predictions[k] = fit.probability(right[k])
        models[k] = fit
    return predictions, models


def matched_shuffle(model, x, y, seed, draws=4999):
    """Permute intact composition vectors within fifths of the content ratio."""
    rng = np.random.default_rng(seed)
    u = ((x - model.center) / model.scale) * model.coef[1:]
    fragments = u[:, 1:].sum(1)
    z = model.coef[0] + u[:, 0]
    errors = np.mean((model.probability(x) - y) ** 2)
    moves = np.empty((draws, len(x)))
    for g in np.array_split(np.argsort(x[:, 0], kind="stable"), 5):
        moves[:, g] = rng.permuted(
            np.broadcast_to(fragments[g], (draws, len(g))), axis=1
        )
    loss = np.mean((sim.sigmoid(z + moves) - y) ** 2, axis=1)
    return float((1 + sum(loss <= errors + 1e-12)) / (draws + 1))


def match_frequency(logits, frequency):
    """Diagnostic only. Requires knowing the destination's measured positive fraction."""
    if logits.ndim != 2 or not np.isfinite(logits).all() or not 0 < frequency < 1:
        raise ValueError("Invalid calibration")
    threshold = np.log(frequency / (1 - frequency))
    lo = threshold - logits.max(0)
    hi = threshold - logits.min(0)
    for _ in range(46):
        mid = (lo + hi) / 2
        left = sim.sigmoid(logits + mid).mean(0) < frequency
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    return sim.sigmoid(logits + (lo + hi) / 2)


def strongest(x, y):
    """Choose one candidate fraction using the source group only."""
    a = x - x.mean(0)
    norm = np.linalg.norm(a, axis=0)
    return int(
        np.argmax(np.abs(a.T @ (y - y.mean())) / np.where(norm > 1e-10, norm, np.inf))
    )
