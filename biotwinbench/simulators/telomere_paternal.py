"""Family transfer of a fixed parental-age contrast. Lengths in bp, ages in years."""

import numpy as np

SPERM = 57.0
HALF = SPERM / 2
SOURCE_SE = HALF * ((1 / 0.32**2 - 1) / (135 - 2)) ** 0.5
OFFSETS = {"sperm": HALF, "swap": -HALF, "blood": -9.5, "newborn": 16.0}


def design(rows):
    """Columns are child length, child age, mother/father length and ages at birth."""
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
        raise ValueError("Expected six finite measurements per trio")
    y, age, mother, father, ma, fa = data.T
    return (
        y,
        np.column_stack(
            (np.ones(len(y)), age, mother / 1000, father / 1000, (ma + fa) / 2)
        ),
        (fa - ma) / 2,
    )


def errors(x, y, counts):
    """Weighted least squares errors, leaving out every copy of the query family.

    Centering and scaling here are an invertible change of basis for the linear
    solves. There is a free intercept, no penalty and no scaling of outcomes.
    """
    z = x.copy()
    scale = x[:, 1:].std(0)
    if np.any(scale == 0):
        raise ValueError("No variation")
    z[:, 1:] = (x[:, 1:] - x[:, 1:].mean(0)) / scale
    xtw = z.T[None, :, :] * counts[:, None, :]
    influence = np.linalg.solve(xtw @ z, xtw)
    denom = 1 - np.einsum("ni,bin->bn", z, influence)
    if (denom < 1e-9).any():
        raise ValueError("Family deletion makes the fit singular")
    return (y - z @ (influence @ y)) / denom[:, :, None]


def predict_errors(rows, counts):
    """Batch of grouped, fully refitted held-out errors. Caller weights each family."""
    y, x, diff = design(rows)
    w = np.asarray(counts, float)
    if w.ndim != 2 or w.shape[1] != len(y) or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("Invalid family weights")
    middle, unit = errors(x, np.column_stack((y, diff)), w).transpose(2, 0, 1)
    out = {
        "midpoint": middle,
        "free": errors(np.column_stack((x, diff)), y[:, None], w)[:, :, 0],
        "history": errors(x[:, :4], y[:, None], w)[:, :, 0],
        "ages": errors(np.column_stack((x[:, [0, 1, 4]], diff)), y[:, None], w)[
            :, :, 0
        ],
    }
    out.update({name: middle - k * unit for name, k in OFFSETS.items()})
    return out, unit


def curve(middle, unit):
    """Held-out MSE for the entire family of fixed effects a - 2*b*k + c*k*k."""
    a, b, c = np.mean(middle**2), np.mean(middle * unit), np.mean(unit**2)
    if a <= 0 or c <= 0:
        raise ValueError("No variation for contrast")
    return {
        "a": a,
        "b": b,
        "c": c,
        "best_slope": b / c,
        "best_pct": 100 * b * b / (a * c),
    }


def precision(rows, target=HALF):
    """Design approximation using an unrestricted homoskedastic fit."""
    y, x, gap = design(rows)
    full = np.column_stack((x, gap))
    beta = np.linalg.lstsq(full, y, rcond=None)[0]
    residual_sd = np.sqrt(np.sum((y - full @ beta) ** 2) / (len(y) - full.shape[1]))
    gap_ss = np.sum((gap - x @ np.linalg.lstsq(x, gap, rcond=None)[0]) ** 2)
    se = residual_sd / np.sqrt(gap_ss)
    return {
        "slope": beta[-1],
        "se": se,
        "residual_sd": residual_sd,
        "gap_rms": np.sqrt(gap_ss / len(y)),
        "n80": int(np.ceil(len(y) * ((1.96 + 0.842) * se / target) ** 2)),
    }
