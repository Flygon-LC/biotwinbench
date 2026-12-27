"""Clinical projections with an optional external blood-measurement term.

Research comparisons on groups of records only. Not a clinical risk calculator.
"""

import numpy as np

LOG_ODDS = np.log(1.4)


def design(x, weights, quadratic=False):
    """Form batched training-only designs. x includes held rows with zero weight."""
    w = weights / weights.sum(1, keepdims=True)
    if x.ndim != 3 or x.shape[:2] != w.shape or np.isinf(x).any():
        raise ValueError("Expected parallel design matrices")

    def normalize(a):
        present = np.isfinite(a)
        denom = (w[:, :, None] * present).sum(1)
        if np.any(denom <= 0):
            raise ValueError("No training observations for predictor")
        m = (w[:, :, None] * np.where(present, a, 0)).sum(1) / denom
        z = np.where(present, a - m[:, None, :], 0.0)
        sd = np.sqrt((w[:, :, None] * z * z).sum(1))
        return z / np.where(sd > 1e-10, sd, 1)[:, None, :]

    z = normalize(x)
    if quadratic:
        i, j = np.triu_indices(z.shape[2])
        z = normalize(np.concatenate((z, z[:, :, i] * z[:, :, j]), axis=2))
    return np.concatenate((np.ones((*w.shape, 1)), z), axis=2)


def solve(x, y, w, offset, penalty, *, binary=True, quadratic=False):
    """Fit weighted logistic or least-squares ridge in batches."""
    if (
        not np.isfinite(penalty)
        or penalty <= 0
        or w.ndim != 2
        or w.shape != y.shape
        or w.shape != offset.shape
    ):
        raise ValueError("Check input shapes and penalty")
    if not np.isfinite([w, y, offset]).all() or np.min(w) < 0 or np.min(w.sum(1)) <= 0:
        raise ValueError("Invalid weights or outcomes")
    if binary and np.any((y != 1) & (y != 0)):
        raise ValueError("Nonbinary outcome")
    z = design(x, w, quadratic)
    n, _, p = z.shape
    weights = w / w.sum(1, keepdims=True)
    ridge = np.eye(p) * penalty
    ridge[0, 0] = 0
    zw = z.transpose(0, 2, 1) * weights[:, None, :]

    def forward(beta):
        return (z @ beta[:, :, None])[:, :, 0] + offset

    if not binary:
        rhs = zw @ (y - offset)[:, :, None]
        return forward(np.linalg.solve(zw @ z + ridge, rhs)[:, :, 0])
    prevalence = (weights * y).sum(1)
    if np.any((prevalence <= 0) | (prevalence >= 1)):
        raise ValueError("Both classes required")
    beta = np.zeros((n, p))
    beta[:, 0] = np.log(prevalence / (1 - prevalence)) - (weights * offset).sum(1)
    for _ in range(60):
        prob = 1 / (1 + np.exp(-np.clip(forward(beta), -45, 45)))
        g = zw @ (prob - y)[:, :, None] + (beta @ ridge)[:, :, None]
        if np.max(abs(g)) < 1e-11:
            return prob
        h = (zw * (prob * (1 - prob))[:, None, :]) @ z + ridge
        delta = np.linalg.solve(h, g)[:, :, 0]
        beta -= delta / np.maximum(1.0, np.max(abs(delta), axis=1, keepdims=True) / 2)
    raise ArithmeticError("Logistic fit failed to converge")


def project(
    clinical,
    y,
    assays,
    *,
    mode="fixed",
    coefficient=LOG_ODDS,
    penalty=0.25,
    counts=None,
    quadratic=False,
    binary=True,
    external=None,
):
    """One prediction per distinct person. Bootstrap copies remain together.

    external is a tuple of baseline and assay arrays for additional people
    with no label. Fit on all labeled people for those predictions.
    """
    n = len(y)
    if clinical.ndim != 2 or clinical.shape[0] != n or y.shape != (n,) or n < 4:
        raise ValueError("Expected one row per participant")
    a = np.atleast_2d(assays)
    if a.shape[1] != n or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("Invalid ratios")
    if counts is None:
        counts = np.ones_like(a)
    if counts.shape[1] != n or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Invalid counts")
    a, counts = np.broadcast_arrays(a, counts)
    idx, held = np.nonzero(counts)
    w = counts[idx].copy()
    w[np.arange(len(held)), held] = 0
    if external is not None:
        ext, extra = external
        if (
            len(a) != 1
            or not np.isfinite(extra).all()
            or np.any(extra <= 0)
            or len(extra) != len(ext)
        ):
            raise ValueError("Invalid extra records")
        clinical = np.vstack((clinical, ext))
        a = np.column_stack((a, extra[None, :]))
        y = np.r_[y, np.zeros(len(extra))]
        w = np.vstack((w, np.repeat(counts, len(extra), axis=0)))
        w = np.pad(w, ((0, 0), (0, len(extra))))
        idx = np.r_[idx, np.zeros(len(extra), int)]
        held = np.r_[held, n + np.arange(len(extra))]
    x = np.broadcast_to(clinical, (len(idx), *clinical.shape))
    shift = np.zeros_like(w, float)
    if mode == "fixed":
        shift = coefficient * (1 - a[idx]) / 0.2
    elif mode in ("free", "split"):
        column = a[idx] if mode == "free" else (a[idx] < 1).astype(float)
        x = np.concatenate((x, column[:, :, None]), axis=2)
    elif mode != "clinical":
        raise ValueError("Unknown comparison")
    pred = solve(
        x,
        np.broadcast_to(y, w.shape),
        w,
        shift,
        penalty,
        binary=binary,
        quadratic=quadratic,
    )
    out = np.zeros(a.shape, float)
    out[idx, held] = pred[np.arange(len(held)), held]
    return out


def log_rates(x, ratio, record, held, mode, penalty=0.25):
    """Constant-rate likelihood with a profiled intercept and whole-person exclusions."""
    n = len(x)
    if (
        record.shape != (n, 2)
        or ratio.shape != (n,)
        or not np.isfinite(record).all()
        or not np.isfinite(ratio).all()
        or np.any(ratio <= 0)
        or np.any(record[:, 0] <= 0)
        or not np.isin(record[:, 1], [0, 1]).all()
    ):
        raise ValueError("Invalid histories")
    if held.ndim != 2 or np.min(held) < 0 or np.max(held) >= n or len(held[0]) < 1:
        raise ValueError("Check exclusions")
    time, observed = record.T
    w = np.ones((len(held), n))
    w[np.arange(len(held))[:, None], held] = 0.0
    w /= w.sum(1, keepdims=True)
    events = w @ observed
    if np.any(events <= 0):
        raise ValueError("No training events")
    offset = np.zeros(n)
    if mode == "fixed":
        offset = LOG_ODDS * (1 - ratio) / 0.2
    elif mode in ("free", "split"):
        x = np.column_stack((x, ratio if mode == "free" else ratio < 1))
    elif mode != "clinical":
        raise ValueError("Unknown rule")
    z = design(np.broadcast_to(x, (len(held), *x.shape)), w)[:, :, 1:]
    beta = np.zeros((len(w), x.shape[1]))
    observed_mean = ((w * observed)[:, None, :] @ z)[:, 0]
    for _ in range(50):
        eta = offset + (z @ beta[:, :, None])[:, :, 0]
        exposure = w * time * np.exp(eta)
        total = exposure.sum(1)
        q = exposure / total[:, None]
        mu = (q[:, None, :] @ z)[:, 0]
        g = mu * events[:, None] - observed_mean + penalty * beta
        if np.max(abs(g)) < 1e-11:
            return (
                np.take_along_axis(eta, held, axis=1) + np.log(events / total)[:, None]
            )
        center = z - mu[:, None, :]
        h = (
            center.transpose(0, 2, 1) * (q * events[:, None])[:, None, :]
        ) @ center + penalty * np.eye(x.shape[1])
        beta -= np.linalg.solve(h, g[:, :, None])[:, :, 0]
    raise ArithmeticError("Rate fit failed to converge")


def cox_scores(x, ratio, record, weights, mode, penalty=0.25):
    """Breslow partial likelihood with ridge per person. Return relative log rates."""
    if x.ndim not in (2, 3) or (x.ndim == 3 and mode != "clinical"):
        raise ValueError("Batch designs must already contain all predictors")
    n = x.shape[-2]
    if (
        record.shape != (n, 2)
        or ratio.shape != (n,)
        or weights.shape[1] != n
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isfinite(record).all()
        or not np.isfinite(ratio).all()
        or np.any(ratio <= 0)
        or np.any(record[:, 0] <= 0)
        or not np.isin(record[:, 1], [0, 1]).all()
        or penalty <= 0
    ):
        raise ValueError("Invalid history or sampling weight")
    time, event = record.T
    if np.any(weights @ event <= 0):
        raise ValueError("No training events")
    off = np.zeros(n)
    if mode == "fixed":
        off = LOG_ODDS * (1 - ratio) / 0.2
    elif mode in ("free", "split"):
        x = np.column_stack((x, ratio if mode == "free" else ratio < 1))
    elif mode != "clinical":
        raise ValueError("Unknown rule")
    if x.ndim == 2:
        x = np.broadcast_to(x, (len(weights), *x.shape))
    z = design(x, weights)[:, :, 1:]
    w = weights / weights.sum(1, keepdims=True)
    times = np.unique(time[event == 1])
    risk = (time[None, :] >= times[:, None]).astype(float)
    event_mass = (w * event) @ (time[:, None] == times[None, :])
    observed = ((w * event)[:, None, :] @ z)[:, 0]
    beta = np.zeros((len(w), x.shape[-1]))
    for _ in range(60):
        eta = off + (z @ beta[:, :, None])[:, :, 0]
        exposure = w * np.exp(eta)
        total = exposure @ risk.T
        # Empty risk sets occur only at times with zero sampled events.
        q = (
            exposure[:, None, :]
            * risk[None, :, :]
            / np.where(total > 0, total, 1)[:, :, None]
        )
        mu = q @ z
        marginal = (event_mass[:, None, :] @ q)[:, 0]
        g = (marginal[:, None, :] @ z)[:, 0] - observed + penalty * beta
        if np.max(abs(g)) < 1e-11:
            return eta
        h = (
            (z.transpose(0, 2, 1) * marginal[:, None, :]) @ z
            - (mu.transpose(0, 2, 1) * event_mass[:, None, :]) @ mu
            + penalty * np.eye(x.shape[-1])
        )
        delta = np.linalg.solve(h, g[:, :, None])[:, :, 0]
        beta -= delta / np.maximum(1.0, np.max(abs(delta), axis=1, keepdims=True) / 2)
    raise ArithmeticError("Cox fit failed to converge")


def shortness(reference, reference_demo, readings, demo, *, adjust=True):
    """Fraction of healthy controls above each age and sex adjusted log ratio."""
    if (
        reference.ndim != 1
        or readings.ndim != 1
        or min(len(readings), len(reference)) < 1
        or not np.isfinite(reference).all()
        or not np.isfinite(readings).all()
        or min(reference.min(), readings.min()) <= 0
    ):
        raise ValueError("Positive measurements required")
    a, b = np.log(reference), np.log(readings)
    if adjust:
        if (
            reference_demo.shape != (len(a), 2)
            or demo.shape != (len(b), 2)
            or not np.isfinite(reference_demo).all()
            or not np.isfinite(demo).all()
        ):
            raise ValueError("Invalid reference covariates")
        center = reference_demo.mean(0)
        beta = np.linalg.lstsq(reference_demo - center, a - a.mean(), rcond=None)[0]
        a = a - (reference_demo - center) @ beta
        b = b - (demo - center) @ beta
    delta = a[None, :] - b[:, None]
    return np.mean((delta > 1e-12) + 0.5 * (abs(delta) <= 1e-12), axis=1)


def event_curves(record, weights, eta, held, horizons):
    """Breslow absolute risks for held-out people with zero training weight."""
    time, event = record.T
    row = np.arange(len(weights))
    if (
        np.any(weights[row, held] != 0)
        or eta.shape != weights.shape
        or not np.isfinite(eta).all()
    ):
        raise ValueError("Invalid exclusions or scores")
    times = np.unique(time[event == 1])
    at_risk = (weights * np.exp(eta)) @ (time[:, None] >= times)
    mass = (weights * event) @ (time[:, None] == times)
    increments = np.divide(mass, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)
    hazard = increments @ (times[:, None] <= horizons)
    return -np.expm1(-np.exp(eta[row, held, None]) * hazard)


def followup(record, weights, held, horizons):
    """Known outcomes, observation flags and fold-specific censoring survival."""
    if np.any(weights[np.arange(len(weights)), held] != 0):
        raise ValueError("Predicted person contributed to censoring fit")
    time, event = record.T
    times = np.unique(time[(event == 0) & (time < horizons.max())])
    denom = weights @ (time[:, None] >= times)
    mass = (weights * (1 - event)) @ (time[:, None] == times)
    loss = np.divide(mass, denom, out=np.zeros_like(mass, dtype=float), where=denom > 0)
    t = time[held, None]
    case = (t <= horizons) & (event[held, None] == 1)
    known = case | (t >= horizons)
    before = times[None, :, None] < np.minimum(t, horizons)[:, None, :]
    survival = np.prod(1 - loss[:, :, None] * before, axis=1)
    return case.astype(float), known, survival
