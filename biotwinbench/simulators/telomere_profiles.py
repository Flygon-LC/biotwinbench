"""Transfer conditional telomere differences across cell subsets, without an intercept."""

import numpy as np

CELLS = "NMBKL"


def covariance(*groups):
    """Pool within-sheet scatter. Optional leading axis indexes resamples."""
    if not groups or any(
        x.shape[-1] != 5 or x.shape[-2] < 2 or not np.isfinite(x).all() for x in groups
    ):
        raise ValueError("expected complete profiles with five columns")
    centered = [x - x.mean(-2, keepdims=True) for x in groups]
    return sum(x.swapaxes(-2, -1) @ x for x in centered) / sum(
        x.shape[-2] for x in groups
    )


def weights(cov, shrink=0.05, constrained=True):
    """Rows are targets, columns are measured predictors. L never enters a subset row."""
    if cov.shape[-2:] != (5, 5) or not 0 <= shrink <= 1:
        raise ValueError("invalid covariance or shrinkage")
    cov = cov * (1 - shrink * (1 - np.eye(5)))
    result = np.zeros_like(cov)
    for j in range(5):
        used = [i for i in range(4) if i != j]
        gram = cov[..., used, :][..., used]
        cross = cov[..., used, j]
        beta, direction = np.moveaxis(
            np.linalg.solve(gram, np.stack([cross, np.ones_like(cross)], axis=-1)),
            -1,
            0,
        )
        if constrained:
            beta += direction * ((1 - beta.sum(-1)) / direction.sum(-1))[..., None]
        result[..., j, used] = beta
    return result


def predict(measured, coefficients, target):
    """A masked query can omit both the target and the overlapping total."""
    j = CELLS.index(target)
    keys = [i for i in range(4) if i != j]
    inputs = np.asarray([measured[CELLS[k]] for k in keys], float)
    if not np.isfinite(inputs).all():
        raise ValueError("missing subset")
    return coefficients[j, keys] @ inputs


def refit(x, y, penalty):
    """Ridge, unscaled predictors in kb, unpenalized intercept."""
    z = x - x.mean(0)
    beta = np.linalg.solve(
        z.T @ z + len(x) * penalty * np.eye(z.shape[1]), z.T @ (y - y.mean())
    )
    return beta, y.mean() - x.mean(0) @ beta


def nested(x, y):
    """Inner validation always excludes the complete outer pair."""
    grid = (0.001, 0.01, 0.1, 1.0, 10.0)
    err = np.zeros(len(grid))
    for i in range(len(x)):
        mask = np.arange(len(x)) != i
        for p, penalty in enumerate(grid):
            beta, a = refit(x[mask], y[mask], penalty)
            err[p] += (a + x[i] @ beta - y[i]) ** 2
    return refit(x, y, grid[np.argmin(err)])


def controls(delta):
    """Full leave-one-pair-out controls with target-specific fitting."""
    out = {
        k: np.empty_like(delta, dtype=float)
        for k in ("mean", "shift", "adjusted", "ridge")
    }
    for j, y in enumerate(delta.T):
        x = delta[:, [i for i in range(4) if i != j]]
        mean = x.mean(1)
        out["mean"][:, j] = mean
        for i in range(len(y)):
            train = np.arange(len(y)) != i
            out["shift"][i, j] = y[train].mean()
            out["adjusted"][i, j] = mean[i] + (y - mean)[train].mean()
            beta, a = nested(x[train], y[train])
            out["ridge"][i, j] = a + x[i] @ beta
    return out


def reliability(cov):
    """Least squares projection of six difference variances onto four noise terms."""
    c = cov[..., :4, :4]
    diag = c.diagonal(axis1=-2, axis2=-1)
    v = diag[..., None, :] + diag[..., :, None] - 2 * c
    sums = v.sum(-1)
    raw = (sums - sums.sum(-1, keepdims=True) / 6) / 2
    w = (1 - np.eye(4)) / np.maximum(raw[..., None, :], 0.01)
    return raw, w / w.sum(-1, keepdims=True)


def opposing(cov):
    """All disjoint contrasts. Each row is target minus learned slope times input."""
    e = np.eye(4)
    a = np.array([e[0] - e[i] for i in [1, 2, 3]])
    b = np.array([e[i] - e[j] for i, j in [(2, 3), (1, 3), (1, 2)]])
    t = np.vstack([a, b])
    x = np.vstack([b, a])
    c = cov[..., :4, :4]
    scale = ((t @ c) * t).sum(-1)
    beta = ((t @ c) * x).sum(-1) / ((x @ c) * x).sum(-1)
    return t, t - beta[..., None] * x, scale


def dual(cov):
    """Two nonnegative factor representations if the projection is feasible."""
    i, j = np.triu_indices(4, 1)
    load = np.array([1.0, 0.0, 0.0, 1.0])
    # Distances of a binary membership and its complement coincide.
    dist = (load[i] - load[j]) ** 2
    design = np.column_stack([np.eye(4)[i] + np.eye(4)[j], dist])
    observed = cov[i, i] + cov[j, j] - 2 * cov[i, j]
    theta = np.linalg.lstsq(design, observed, rcond=None)[0]
    if min(theta) < 0:
        raise ValueError("no nonnegative interpretation of this projection")
    rules = []
    for u in (load, 1 - load):
        c = np.eye(5)
        c[:4, :4] = np.diag(theta[:4]) + theta[4] * np.outer(u, u)
        rules.append(weights(c, 0)[:4, :4])
    return theta, np.stack(rules), float(np.linalg.norm(observed - design @ theta))


def anchor(readings, design=None):
    """Two decompositions of the same cross-covariance relative to the fifth channel."""
    z = readings - readings.mean(axis=-2, keepdims=True)
    if design is not None:
        h = design - design.mean(axis=-2, keepdims=True)
        ht = h.swapaxes(-2, -1)
        z = z - h @ np.linalg.solve(ht @ h, ht @ z)

    def cross(a, b):
        return (a * b).mean(axis=-1)

    n, m, b, k, g = np.moveaxis(z, -1, 0)
    return np.stack(
        [
            cross(n - m, k - g),
            cross(m - n, b - g),
            cross(k - b, n - g),
            cross(b - k, m - g),
            cross(n - m, k - b),
        ],
        axis=-1,
    )
