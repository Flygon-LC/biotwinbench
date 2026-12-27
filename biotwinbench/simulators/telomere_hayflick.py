"""Dimensionless two-parameter Hayflick-gated physical telomere simulator."""

from dataclasses import dataclass

import numpy as np

PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)


def origin_slope(steps, changes, weights=None):
    """Weighted OLS slope through the origin clipped to nonpositive rates."""
    c = np.asarray(steps, float)
    y = np.asarray(changes, float)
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
        raise ValueError("Invalid step or change vector")
    denom = float(np.sum(w * c * c))
    if denom <= 1e-12:
        return 0.0
    return min(0.0, float(np.sum(w * c * y) / denom))


@dataclass(frozen=True)
class HayflickParams:
    beta_div: float
    d_max: float
    beta_cal: float
    beta_pas: float

    @classmethod
    def fit(cls, trajectories, line_weights=None):
        """Estimate physical constants strictly from training trajectories."""
        lw = {} if line_weights is None else line_weights
        div_c, div_y, div_w = [], [], []
        cal_c, cal_y, cal_w = [], [], []
        pas_c, pas_y, pas_w = [], [], []
        pdls = []

        for tr in trajectories:
            w = float(lw.get(tr["line"], 1.0))
            if w <= 0:
                continue
            pts = tr["points"]
            p0 = pts[0]
            y0 = float(np.log(p0[3]))
            for pk in pts[1:]:
                dy = float(np.log(pk[3])) - y0
                cal_c.append(pk[0] - p0[0])
                cal_y.append(dy)
                cal_w.append(w)
                pas_c.append(pk[1] - p0[1])
                pas_y.append(dy)
                pas_w.append(w)
                if tr["tert"] == 0:
                    div_c.append(pk[2] - p0[2])
                    div_y.append(dy)
                    div_w.append(w)
            if tr["tert"] == 0:
                cnt = max(1, round(w))
                pdls.extend([p[2] for p in pts] * cnt)

        if not pdls:
            raise ValueError("Need at least one TERT- training trajectory")
        return cls(
            beta_div=origin_slope(div_c, div_y, div_w),
            d_max=float(np.percentile(pdls, 95.0)),
            beta_cal=origin_slope(cal_c, cal_y, cal_w),
            beta_pas=origin_slope(pas_c, pas_y, pas_w),
        )

    def velocity(self, t1, t2, d1, d2, arrested=False):
        if not np.isfinite([t1, t2, d1, d2]).all() or t2 <= t1:
            raise ValueError("Invalid prefix times or divisions")
        return 0.0 if arrested else float(np.clip((d2 - d1) / (t2 - t1), 0.0, 2.0))

    def project_divisions(
        self, t1, t2, d1, d2, future_times, tert_gate=0, arrested=False, saturate=True
    ):
        ft = np.asarray(future_times, float)
        if not np.isfinite(ft).all() or np.any(ft < t2) or tert_gate not in (0, 1):
            raise ValueError("Invalid future times or gate")
        r0 = self.velocity(t1, t2, d1, d2, arrested=arrested)
        dt = ft - float(t2)
        if not saturate or tert_gate == 1 or arrested or r0 <= 0.0:
            return r0 * dt, r0
        d_rem = max(5.0, self.d_max - float(d2))
        return d_rem * (1.0 - np.exp(-r0 * dt / d_rem)), r0

    def forecast_from_prefix(
        self,
        t1,
        t2,
        d1,
        d2,
        l1,
        l2,
        future_times,
        tert_gate=0,
        arrested=False,
        saturate=True,
        denoised=True,
    ):
        if l1 <= 0 or l2 <= 0:
            raise ValueError("Physical telomere measurements must be positive")
        y1, y2 = float(np.log(l1)), float(np.log(l2))
        fd, _ = self.project_divisions(
            t1,
            t2,
            d1,
            d2,
            future_times,
            tert_gate=tert_gate,
            arrested=arrested,
            saturate=saturate,
        )
        eff = 0.0 if tert_gate == 1 else self.beta_div
        d12 = max(0.0, float(d2 - d1))
        anchor = 0.5 * ((y1 + eff * d12) + y2) if denoised else y2
        return anchor + eff * fd

    def forecast_calendar_drift(self, t1, t2, l1, l2, future_times, denoised=True):
        ft = np.asarray(future_times, float)
        y1, y2 = float(np.log(l1)), float(np.log(l2))
        anchor = 0.5 * ((y1 + self.beta_cal * (t2 - t1)) + y2) if denoised else y2
        return anchor + self.beta_cal * (ft - t2)

    def forecast_known_divisions(
        self, d1, d2, l1, l2, future_divisions, tert_gate=0, denoised=True
    ):
        fd = np.maximum(0.0, np.asarray(future_divisions, float) - float(d2))
        y1, y2 = float(np.log(l1)), float(np.log(l2))
        eff = 0.0 if tert_gate == 1 else self.beta_div
        d12 = max(0.0, float(d2 - d1))
        anchor = 0.5 * ((y1 + eff * d12) + y2) if denoised else y2
        return anchor + eff * fd


def ridge_predict(xt, yt, xe, penalty, weights=None):
    xt = np.asarray(xt, float)
    yt = np.asarray(yt, float)
    xe = np.asarray(xe, float)
    w = np.ones(len(yt), float) if weights is None else np.asarray(weights, float)
    wn = w / float(np.sum(w))
    my = float(wn @ yt)
    mx = wn @ xt
    xc = xt - mx
    sd = np.sqrt(wn @ (xc**2))
    sd = np.where(sd < 1e-12, 1.0, sd)
    zt = xc / sd
    gram = (zt * wn[:, None]).T @ zt + penalty * np.eye(xt.shape[1])
    rhs = (zt * wn[:, None]).T @ (yt - my)
    return my + ((xe - mx) / sd) @ np.linalg.solve(gram, rhs)


def tune_group_ridge(x_rows, y_rows, groups, row_weights, group_mult=None):
    x = np.asarray(x_rows, float)
    y = np.asarray(y_rows, float)
    g = np.asarray(groups)
    rw = np.asarray(row_weights, float)
    mult = {} if group_mult is None else group_mult
    active = [u for u in dict.fromkeys(g.tolist()) if mult.get(u, 1.0) > 0]
    w_all = np.array([rw[i] * mult.get(g[i], 1.0) for i in range(len(y))], float)
    if len(active) < 2:
        return PENALTIES[2], w_all
    best_p = PENALTIES[2]
    best_score = float("inf")
    for p in PENALTIES:
        num, den = 0.0, 0.0
        for held in active:
            tr = (g != held) & (w_all > 0)
            va = g == held
            pred = ridge_predict(x[tr], y[tr], x[va], p, w_all[tr])
            num += float(np.sum(w_all[va] * (pred - y[va]) ** 2))
            den += float(np.sum(w_all[va]))
        score = num / den
        if score < best_score - 1e-12:
            best_score = score
            best_p = p
    return best_p, w_all
