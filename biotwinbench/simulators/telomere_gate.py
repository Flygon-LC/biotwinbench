"""End-replication mitotic counter gated by telomerase activity across labs."""

import numpy as np

PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)


def fit_rate(deltas_clock, deltas_state, weights=None):
    """OLS slope through the origin clipped to nonpositive attrition rates."""
    c = np.asarray(deltas_clock, float)
    y = np.asarray(deltas_state, float)
    w = np.ones_like(c) if weights is None else np.asarray(weights, float)
    if (
        c.ndim != 1
        or y.ndim != 1
        or w.ndim != 1
        or not (len(c) == len(y) == len(w))
        or len(c) == 0
        or not all(np.isfinite(a).all() for a in (c, y, w))
        or np.any(w < 0)
    ):
        raise ValueError("Invalid clock deltas")
    denom = float(np.sum(w * c * c))
    if denom <= 1e-12:
        return 0.0
    slope = float(np.sum(w * c * y) / denom)
    return min(0.0, slope)


def project_divisions(t1, t2, d1, d2, future_times, arrested=False):
    """Strictly causal division projection using only prefix observations."""
    ft = np.asarray(future_times, float)
    if not np.isfinite([t1, t2, d1, d2]).all() or not np.isfinite(ft).all():
        raise ValueError("Non-finite times or divisions")
    if t2 <= t1:
        raise ValueError("Prefix times must strictly increase")
    if np.any(ft < t2):
        raise ValueError("Future times precede prefix cutoff")
    rate = 0.0 if arrested else float(np.clip((d2 - d1) / (t2 - t1), 0.0, 2.0))
    return rate * (ft - t2), rate


def project_hayflick(t1, t2, d1, d2, future_times, d_max, tert_gate=0, arrested=False):
    """Causal division projection saturating smoothly toward proliferative ceiling."""
    linear, rate = project_divisions(t1, t2, d1, d2, future_times, arrested=arrested)
    if not np.isfinite(d_max) or d_max <= 0 or tert_gate not in (0, 1):
        raise ValueError("Invalid ceiling or gate")
    if tert_gate == 1 or arrested or rate <= 0.0:
        return linear, rate
    d_rem = max(5.0, float(d_max) - float(d2))
    ft = np.asarray(future_times, float)
    saturated = d_rem * (1.0 - np.exp(-rate * (ft - t2) / d_rem))
    return saturated, rate


def forecast_trajectory(
    l1, l2, prefix_step, future_steps, rate, tert_gate=0, denoised=True
):
    """Forecast future states from a two-visit prefix using one physical rate."""
    fs = np.asarray(future_steps, float)
    if (
        not np.isfinite([l1, l2, prefix_step, rate]).all()
        or not np.isfinite(fs).all()
        or tert_gate not in (0, 1)
    ):
        raise ValueError("Invalid trajectory inputs")
    eff_rate = 0.0 if tert_gate == 1 else float(rate)
    if denoised:
        anchor = 0.5 * ((l1 + eff_rate * prefix_step) + l2)
    else:
        anchor = float(l2)
    return anchor + eff_rate * fs


def ridge_fit_predict(x_train, y_train, x_test, penalty, sample_weights=None):
    """Weighted ridge regression with unpenalized intercept."""
    xt = np.asarray(x_train, float)
    yt = np.asarray(y_train, float)
    xe = np.asarray(x_test, float)
    w = (
        np.ones(len(yt), float)
        if sample_weights is None
        else np.asarray(sample_weights, float)
    )
    w_sum = float(np.sum(w))
    if w_sum <= 0 or penalty <= 0:
        raise ValueError("Invalid weights or penalty")
    wn = w / w_sum
    my = float(wn @ yt)
    mx = wn @ xt
    xc = xt - mx
    sd = np.sqrt(wn @ (xc**2))
    sd = np.where(sd < 1e-12, 1.0, sd)
    zt = xc / sd
    gram = (zt * wn[:, None]).T @ zt + penalty * np.eye(xt.shape[1])
    rhs = (zt * wn[:, None]).T @ (yt - my)
    beta = np.linalg.solve(gram, rhs)
    return my + ((xe - mx) / sd) @ beta


def tune_donor_ridge(x_rows, y_rows, donor_ids, traj_weights, donor_mult=None):
    """Select ridge penalty by inner leave-one-donor-out CV on training donors."""
    x = np.asarray(x_rows, float)
    y = np.asarray(y_rows, float)
    d = np.asarray(donor_ids)
    tw = np.asarray(traj_weights, float)
    mult = {} if donor_mult is None else donor_mult
    donors = [u for u in dict.fromkeys(d.tolist()) if mult.get(u, 1.0) > 0]
    row_w = np.array([tw[i] * mult.get(d[i], 1.0) for i in range(len(y))], float)
    if len(donors) < 2:
        return PENALTIES[2], row_w
    best_p = PENALTIES[2]
    best_loss = float("inf")
    for p in PENALTIES:
        losses = []
        weights = []
        for held in donors:
            tr = (d != held) & (row_w > 0)
            va = d == held
            pred = ridge_fit_predict(x[tr], y[tr], x[va], p, row_w[tr])
            losses.append(float(np.sum(row_w[va] * (pred - y[va]) ** 2)))
            weights.append(float(np.sum(row_w[va])))
        score = sum(losses) / sum(weights)
        if score < best_loss - 1e-12:
            best_loss = score
            best_p = p
    return best_p, row_w
