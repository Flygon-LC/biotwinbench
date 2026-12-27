"""Statistical readouts of observed telomeric junctions in archived samples."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import GradientBoostingClassifier

from .telomere_terra import weights


def fields(d):
    if d["core"].shape[1] != 10:
        raise ValueError("Only the ten non-outcome context columns are allowed")
    return np.column_stack((d["core"], d["signatures"], d["dna"], d["variant"]))


def features(v, kind):
    basic = v[:, :10]
    br = basic[:, 7:8]
    dna = v[:, 49:51]
    pattern = v[:, 51:]
    parts = []
    if not kind.startswith("offset"):
        parts = [br, br**2]
    if not kind.startswith("breaks"):
        parts.append(np.delete(basic, 7, axis=1))
        if not kind.startswith("lean"):
            parts.append(v[:, 10:49])
    if kind.endswith(("DNA", "Full")):
        parts.append(dna)
    if kind.endswith(("Variants", "Full")):
        parts.append(pattern)
    if kind.startswith("flex"):
        q = basic[:, [0, 3, 4, 6]]
        if kind.endswith("Full"):
            q = np.column_stack([q, dna, pattern])
        parts.extend([q**2, q * br])
    return np.column_stack(parts)


def prepare(source, test):
    raw = fields(source)
    med = np.nanmedian(raw, axis=0)
    if not np.isfinite(med).all():
        raise ValueError("empty source column")
    imputed = np.where(np.isnan(raw), med, raw)
    lo, hi = np.percentile(imputed, [1, 99], axis=0)
    # Preserve rare binary labels irrespective of percentiles.
    for i in [1, 2, 5, 8, 9]:
        lo[i], hi[i] = 0, 1
    return np.clip(imputed, lo, hi), np.clip(
        np.where(np.isnan(fields(test)), med, fields(test)), lo, hi
    )


def offset_fit(x, y, w, br):
    z = np.column_stack((np.ones(len(y)), x))

    def objective(b):
        t = z @ b + br
        u = np.exp(np.minimum(40, t))
        loss = np.where(y, -np.log(-np.expm1(-u)), u)
        score = np.where(y, -u / np.expm1(np.minimum(u, 700)), u)
        return w @ loss + 0.005 * (b[1:] @ b[1:]), z.T @ (w * score) + 0.01 * np.r_[
            0, b[1:]
        ]

    initial = np.zeros(z.shape[1])
    initial[0] = np.log(w @ y) - w @ br
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    if not result.success:
        raise ValueError("offset failure")
    return result.x


def estimate(a, b, y, w, kind, *, model="logistic"):
    x = features(a, kind)
    z = features(b, kind)
    mu = w @ x
    sd = np.sqrt(w @ ((x - mu) ** 2))
    sd[sd < 1e-8] = 1
    x = (x - mu) / sd
    z = (z - mu) / sd
    if model == "boost":
        return (
            GradientBoostingClassifier(
                n_estimators=80,
                max_depth=2,
                learning_rate=0.04,
                min_samples_leaf=12,
                random_state=14,
            )
            .fit(x, y, sample_weight=w)
            .predict_proba(z)[:, 1]
        )
    if kind.startswith("offset"):
        beta = offset_fit(x, y, w, a[:, 7])
        return -np.expm1(-np.exp(np.minimum(40, b[:, 7] + beta[0] + z @ beta[1:])))
    if model == "count":
        return w @ y + z @ np.linalg.solve(
            (x.T * w) @ x + 0.01 * np.eye(x.shape[1]), x.T @ (w * y)
        )
    if model != "logistic":
        raise ValueError("unknown model")
    x = np.column_stack([np.ones(len(y)), x])
    beta = np.zeros(x.shape[1])
    reg = np.full(x.shape[1], 0.01)
    reg[0] = 0
    for _ in range(50):
        p = expit(x @ beta)
        g = x.T @ (w * (p - y)) + reg * beta
        if np.max(np.abs(g)) < 1e-9:
            return expit(beta[0] + z @ beta[1:])
        beta -= np.linalg.solve((x.T * (w * p * (1 - p))) @ x + np.diag(reg), g)
    raise ValueError("unconverged fit")


def project(source, test, names, model="logistic"):
    a, b = prepare(source, test)
    y = (
        np.log1p(source["events"])
        if model == "count"
        else (source["events"] > 0).astype(float)
    )
    w = weights(source["g"])
    return {k: estimate(a, b, y, w, k, model=model) for k in names}
