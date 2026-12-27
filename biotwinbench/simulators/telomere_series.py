"""A repeated-measurement model for the shared-reading and separate-window tests."""

import numpy as np

PUBLISHED = -0.390


def timing(gaps, w):
    """Equal independent visit noise, no persistent variation in true rate."""
    if (
        gaps.ndim != 2
        or gaps.shape[1] < 2
        or not np.isfinite(gaps).all()
        or np.any(gaps <= 0)
    ):
        raise ValueError("Two positive intervals required")
    u, v = (gaps[:, :2] ** -2.0).T
    return -(w @ np.sqrt(u * v)) / (2 * np.sqrt((w @ u) * (w @ v)))


def block(t, sex, waves, stop):
    """Only use age and scheduled visit metadata through the requested endpoint."""
    return np.column_stack(
        (t[:, 0], sex, np.diff(t[:, :stop], axis=1), waves[:, :stop])
    )


def residual(x, y, w):
    if y.ndim != 2 or w.ndim != 1 or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Positive training mass and 2D targets required")
    design = np.column_stack((np.ones(len(x)), x))
    wt = np.sqrt(w)[:, None]
    b = np.linalg.lstsq(design * wt, y * wt, rcond=1e-10)[0]
    return y - design @ b


def age_correlation(age, rate, w):
    """Partial correlations with a shared age control, batched family weights."""
    weights = w / w.sum(1, keepdims=True)
    z = np.column_stack((age, rate))
    mean = weights @ z
    mat = (weights @ ((z[:, :, None] * z[:, None, :]).reshape(len(z), -1))).reshape(
        len(w), z.shape[1], -1
    )
    cov = mat - mean[:, :, None] * mean[:, None, :]
    c = cov[:, 1:, 1:] - cov[:, 1:, 0:1] * cov[:, 0:1, 1:] / cov[:, 0:1, 0:1]
    return c[:, 0, 1:] / np.sqrt(c[:, 0, 0:1] * np.diagonal(c, axis1=1, axis2=2)[:, 1:])


def paired_moments(t, y, w):
    """Signed slope variance and diffusion moment under the specified model."""
    a, b, c = np.diff(t, axis=1).T
    raw = np.diff(y, axis=1)
    drift = (w @ raw.sum(1)) / (w @ (a + b + c))
    u, v, r = [
        z[None, :] - drift[:, None] * dt for z, dt in zip(raw.T, (a, b, c), strict=True)
    ]
    slope = (w * u * r).sum(1) / (w @ (a * c))
    diffusion = ((w * (u + v) * (v + r)).sum(1) - slope * (w @ ((a + b) * (b + c)))) / (
        w @ b
    )
    nested = ((w * (u + v + r) * v).sum(1) - slope * (w @ ((a + b + c) * b))) / (w @ b)
    np.testing.assert_allclose(diffusion, nested, atol=1e-11)
    return slope, diffusion


def apply_update(pred, initial_residual, scale, weight):
    return pred + initial_residual * scale * weight
