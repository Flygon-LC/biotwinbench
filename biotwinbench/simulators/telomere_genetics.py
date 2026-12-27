"""Simulate transfer of population-level telomere assay effects across loci.

The two-channel observation model is deliberately separate from any aging
trajectory. All coordinates, slopes and errors here describe associations.
"""

import numpy as np

GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
NAMES = ("sequence", "pcr", "average", "joint", "interaction", "ridge", "position")


def observe(seq, pcr, near):
    shared = (seq + pcr) * 0.5
    return shared + near * (seq - pcr) * 0.5


def design(seq, pcr, distance, boundary=2.0):
    near = (distance < boundary).astype(float)
    joint = np.column_stack([seq, pcr])
    interaction = np.column_stack([joint, joint * near[:, None]])
    extra = np.column_stack([np.log1p(distance), np.abs(seq - pcr)])
    return {
        "sequence": joint[:, :1],
        "pcr": joint[:, 1:],
        "average": joint.mean(axis=1, keepdims=True),
        "joint": joint,
        "interaction": interaction,
        "ridge": np.column_stack([interaction, *[joint * v[:, None] for v in extra.T]]),
        "position": observe(seq, pcr, near)[:, None],
    }


def fit(x, y, se, penalty=0.0):
    x = x / se[:, None]
    y = y / se
    if penalty == 0.0:
        return np.linalg.lstsq(x, y, rcond=None)[0]
    scale = np.linalg.norm(x, axis=0)
    scale[scale == 0] = 1.0
    a = x / scale
    return np.linalg.solve(a.T @ a + penalty * np.eye(x.shape[1]), a.T @ y) / scale


def choose(x, y, se, groups):
    errors = np.zeros(len(GRID))
    for g in np.unique(groups):
        train = groups != g
        for i, p in enumerate(GRID):
            pred = x[~train] @ fit(x[train], y[train], se[train], p)
            errors[i] += np.sum(((pred - y[~train]) / se[~train]) ** 2)
    return GRID[np.argmin(errors)]


def predict(seq, pcr, distance, y, se, groups, boundary=2.0, names=NAMES):
    arrays = [seq, pcr, distance, y, se, groups]
    if not all(
        a.ndim == 1 and a.shape == y.shape and np.isfinite(a).all() for a in arrays
    ):
        raise ValueError("Expected equally sized finite vectors")
    if np.any(se <= 0) or np.any(distance < 0) or len(np.unique(groups)) < 3:
        raise ValueError("Need positive errors, distances >= 0 and three chromosomes")
    columns = design(seq, pcr, distance, boundary)
    out = {k: np.empty(len(y)) for k in names}
    for g in np.unique(groups):
        train = groups != g
        for k in names:
            x = columns[k]
            args = x[train], y[train], se[train]
            p = choose(*args, groups[train]) if k == "ridge" else 0.0
            out[k][~train] = x[~train] @ fit(*args, p)
    return out


def disagreement(pc1, pcr, pc_se, pcr_se):
    """Heuristic for a dominant assay-specific signal. The assays share people."""
    seq = 2 * np.sqrt(0.77) * pc1 - pcr
    return np.abs(seq - pcr) > 8 * np.hypot(pc_se, pcr_se)


def alternatives(pc1, flag, seq, pcr, y, se, groups):
    """A robust regression and two refitted single-index alternatives."""
    from scipy.optimize import least_squares

    cols = np.column_stack([seq, pcr])
    out = {k: np.empty(len(y)) for k in ("pc1", "screen", "huber")}
    for g in np.unique(groups):
        tr = groups != g
        for k, x in (("pc1", pc1), ("screen", pc1 * (~flag))):
            out[k][~tr] = x[~tr, None] @ fit(x[tr, None], y[tr], se[tr])
        a = cols[tr] / se[tr, None]
        b = y[tr] / se[tr]
        robust = least_squares(
            lambda w, a=a, b=b: a @ w - b,
            np.zeros(2),
            jac=lambda w, a=a: a.copy(),
            loss="huber",
            f_scale=1.345,
            ftol=1e-12,
            gtol=1e-12,
            xtol=1e-12,
        )
        if not robust.success:
            raise ValueError("Huber fit did not converge")
        out["huber"][~tr] = cols[~tr] @ robust.x
    return out
