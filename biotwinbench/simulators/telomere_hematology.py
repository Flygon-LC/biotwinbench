"""Adult cell-specific cross-sectional telomere gradients and a linear age readout."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


@dataclass
class Moment:
    centers: np.ndarray
    cov: np.ndarray
    count: np.ndarray

    def errors(self, model):
        """Score one or more linear predictions on these moments."""
        vector, intercept = model
        offset = (self.centers @ vector[..., None])[..., 0] - intercept
        return (self.count * offset**2).sum(-1) + np.einsum(
            "...i,...ij,...j->...", vector, self.cov, vector
        )

    def predict(self, model, x, sex):
        vector, intercept = model
        return intercept[sex] - x @ vector[1:]


def stats(data, w=None):
    """Return sex-specific means and pooled within-sex covariance for [age, L, ...]."""
    z, sex = data
    if w is None:
        w = np.ones(len(z))
    if (
        z.ndim != 2
        or z.shape[1] < 2
        or not np.isfinite(z).all()
        or not np.isin(sex, [0, 1]).all()
        or np.any(w < 0)
    ):
        raise ValueError("invalid panel")
    w = w / w.sum(-1, keepdims=True)
    indicator = (sex[:, None] == np.arange(2)).astype(float)
    count = w @ indicator
    if np.any(count <= 0):
        raise ValueError("empty sex stratum")
    means = np.stack([(w * col) @ z for col in indicator.T], axis=-2) / count[..., None]
    outer = (z[:, :, None] * z[:, None, :]).reshape(len(z), -1)
    cov = (w @ outer).reshape((*w.shape[:-1], z.shape[1], z.shape[1])) - np.einsum(
        "...i,...ij,...ik->...jk", count, means, means
    )
    return Moment(means, cov, count)


def readout(m, method, rates=None, cols=None):
    """Fit [age minus prediction] coefficients. All offsets and variances come from m."""
    n = m.cov.shape[-1] - 1
    cols = np.arange(n) if cols is None else np.asarray(cols, int)
    if len(np.unique(cols)) != len(cols) or np.any(cols < 0) or np.any(cols >= n):
        raise ValueError("invalid channels")
    var = m.cov[..., 0, 0]
    h = m.cov[..., 0, 1:][..., cols]
    q = m.cov[..., 1:, 1:][..., cols, :][..., cols]
    if method == "mean":
        b = np.broadcast_to((h.sum(-1) / q.sum((-1, -2)))[..., None], h.shape)
    elif method == "sex":
        b = np.zeros_like(h)
    else:
        eye = np.eye(len(cols))
        if method in ("external", "fitted", "shared"):
            if method == "fitted":
                slope = h / var[..., None]
            else:
                slope = np.asarray(rates)[..., cols]
                if method == "shared":
                    slope = np.broadcast_to(slope.mean(-1, keepdims=True), slope.shape)
            trend = var[..., None, None] * slope[..., None] * slope[..., None, :]
            res = (
                q
                - h[..., None] * slope[..., None, :]
                - slope[..., None] * h[..., None, :]
                + trend
            )
            q = (0.95 + 0.05 * eye) * res + trend
            h = var[..., None] * slope
        elif method == "ridge":
            q = q * (1 + 0.01 * eye)
        elif method != "ols":
            raise ValueError(method)
        b = np.linalg.solve(q, h[..., None])[..., 0]
    vec = np.zeros((*b.shape[:-1], n + 1))
    vec[..., 0] = 1
    vec[..., 1 + cols] = -b
    intercept = (m.centers @ vec[..., None])[..., 0]
    return vec, intercept


def assignments(m, rates):
    return readout(m, "external", np.array(list(permutations(rates))))


def trees(train, test):
    z, sex = train
    learner = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=2,
        min_samples_leaf=12,
        learning_rate=0.04,
        random_state=149,
    )
    learner.fit(np.column_stack([sex, z[:, 1:]]), z[:, 0])
    z, sex = test
    return learner.predict(np.column_stack([sex, z[:, 1:]]))


def clock(age, sex, adult=True):
    """Integrate three age-specific rates to the observation time."""
    a = np.asarray(age, float)
    v = [np.ones_like(a), sex, np.minimum(1, a), np.maximum(0, a - 1)]
    if adult:
        v[-1] = np.minimum(17, v[-1])
        v.append(np.maximum(a - 18, 0))
    return np.column_stack(v)


def path_fit(data, variant="full"):
    z, sex = data
    x = clock(z[:, 0], sex, variant != "early")
    coef = np.linalg.lstsq(x, z[:, 1:], rcond=None)[0]
    if variant == "common":
        coef[2:, 1:] = coef[2:, 1:].mean(axis=1, keepdims=True)
        coef[:2, 1:] = np.linalg.lstsq(
            x[:, :2], z[:, 2:] - x[:, 2:] @ coef[2:, 1:], rcond=None
        )[0]
    res = z[:, 1:] - x @ coef
    cov = res.T @ res / len(res)
    diag = np.diag(np.diag(cov))
    return coef, diag if variant == "independent" else 0.95 * cov + 0.05 * diag


def age_posterior(data, values, sex, variant="full"):
    """Condition on observed values. No test ages enter this calculation."""
    coef, cov = path_fit(data, variant)
    ages = data[0][:, 0]
    path = clock(ages, np.zeros_like(ages), variant != "early") @ coef
    delta = (values - sex[:, None] * coef[1])[:, None, :] - path
    whitened = delta @ np.linalg.inv(np.linalg.cholesky(cov)).T
    score = -0.5 * np.square(whitened).sum(-1)
    p = np.exp(score - score.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def distribution_loss(ages, p, truth):
    """Discrete CRPS using the sum of distances to truth minus half the Gini difference."""
    if (
        p.shape != (len(truth), len(ages))
        or not np.allclose(p.sum(1), 1)
        or not np.all(p >= 0)
    ):
        raise ValueError("malformed distribution")
    order = np.argsort(ages)
    a = ages[order]
    w = p[:, order]
    c = np.cumsum(w, axis=1)
    first = (np.abs(truth[:, None] - a) * w).sum(1)
    dispersion = (c[:, :-1] * (1 - c[:, :-1])) @ np.diff(a)
    lo = a[(c >= 0.1).argmax(1)]
    hi = a[(c >= 0.9).argmax(1)]
    return {
        "crps": first - dispersion,
        "mse": (w @ a - truth) ** 2,
        "coverage": (truth >= lo) & (truth <= hi),
        "width": hi - lo,
    }


def conditional(m, size, linked, shrink=0.05, common=False):
    """Read out two tissue states separately from a shared weighted Gram matrix.

    Columns are time basis, the two masked channels in turn, and background
    measurements. Each output vector represents target minus prediction.
    """
    q = m[..., :size, :size]
    h = m[..., :size, size:]
    beta = np.linalg.pinv(q, hermitian=True, rcond=1e-12) @ h
    if common:
        beta[..., 2:, :] = beta[..., 2:, :].mean(-1, keepdims=True)
        rem = h[..., :2, :] - q[..., :2, 2:] @ beta[..., 2:, :]
        beta[..., :2, :] = np.linalg.solve(q[..., :2, :2], rem)
    a = np.zeros((*q.shape[:-2], m.shape[-1], h.shape[-1]))
    a[..., :size, :] = -beta
    a[..., size:, :] = np.eye(h.shape[-1])
    cov = a.swapaxes(-1, -2) @ m @ a
    cov *= 1 - shrink + shrink * np.eye(h.shape[-1])
    out = a[..., :, :2].copy()
    for j in (0, 1):
        i = [1 - j if v == 0 else v for v in linked]
        if not i:
            continue
        b = cov[..., i, :][..., i]
        weights = np.linalg.solve(b, cov[..., i, j, None])
        out[..., j] -= (a[..., i] @ weights)[..., 0]
    return out


def align_panel(source, calibration, rule, scaling="granulocyte"):
    """Return native-unit error vectors by transforming residuals, never test subjects."""
    if scaling not in ("granulocyte", "none", "all"):
        raise ValueError(scaling)
    beta = (
        np.linalg.pinv(source[..., :5, :5], hermitian=True, rcond=1e-12)
        @ source[..., :5, 5:]
    )
    r = np.zeros_like(source[..., 5:])
    r[..., :5, :] = -beta
    r[..., 5:, :] = np.eye(4)
    ns = source[..., 0, 0, None]
    nc = calibration[..., 0, 0, None]
    if np.any(nc < 1):
        raise ValueError("empty calibration panel")
    diff = (calibration[..., 0:1, :] @ r)[..., 0, :] / nc
    common = diff.mean(-1, keepdims=True)
    shift = common + (diff - common) * nc / (nc + 4)
    base = np.diagonal(r.swapaxes(-1, -2) @ source @ r, axis1=-2, axis2=-1) / ns
    ss = (
        np.diagonal(r.swapaxes(-1, -2) @ calibration @ r, axis1=-2, axis2=-1)
        - nc * diff**2
    )
    ratio = np.sqrt((np.maximum(ss, 0) / base + 12) / (nc + 12))
    if scaling == "granulocyte":
        ratio[..., [0, 1, 3]] = 1
    if scaling == "none":
        ratio[..., :] = 1
    # Map observations back onto the training scale then restore each target's units.
    transform = np.broadcast_to(np.eye(9), source.shape).copy()
    transform[..., 5:] += r * (1 / ratio - 1)[..., None, :]
    transform[..., 0, 5:] -= shift / ratio
    return (
        np.einsum("...ij,...jkl->...ikl", transform, rule) * ratio[..., None, :, None]
    )
