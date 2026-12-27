"""Landmark forecasts with site exclusion and training-only disease calibration."""

import numpy as np


def folds(site, n=5):
    groups, idx, sizes = np.unique(site, return_inverse=True, return_counts=True)
    if len(groups) < n or n < 2:
        raise ValueError("Too few sites")
    bins = np.zeros(n, int)
    choice = np.zeros(len(groups), int)
    for j in np.argsort(-sizes, kind="stable"):
        k = bins.argmin()
        choice[j] = k
        bins[k] += sizes[j]
    return choice[idx]


def calibrated(train, test):
    """Centered midrank relative to training readings, including ties and extremes."""
    if (
        not len(train)
        or train.ndim != 2
        or test.ndim != 2
        or train.shape[1] != test.shape[1]
    ):
        raise ValueError("Incompatible rank inputs")
    if not (np.isfinite(train).all() and np.isfinite(test).all()):
        raise ValueError("Nonfinite ranks")
    out = []
    for a, b in zip(train.T, test.T, strict=True):
        s = np.sort(a)
        out.append(
            (s.searchsorted(b, "left") + s.searchsorted(b, "right")) / (2 * len(s))
            - 0.5
        )
    return np.column_stack(out)


def design(c, a, tr, extra=None, weights=None):
    st = np.eye(4)[a[:, 0].astype(int) - 1]
    hist = np.column_stack([c == k for k in sorted(set(c[tr]))])
    clin = np.c_[
        st,
        hist,
        (st[:, :, None] * hist[:, None, :]).reshape(len(c), -1),
        a[:, 1:4],
        a[:, 1] ** 2,
    ]
    raw = a[:, 4:13] if extra is None else np.c_[a[:, 4:13], extra]
    ranks = np.zeros_like(raw, dtype=float)
    for group in sorted(set(c)):
        m = c == group
        use = tr[m[tr]]
        if not len(use):
            raise ValueError("Unseen disease")
        ranks[m] = calibrated(raw[use], raw[m])
    control = ranks[:, :6]
    marker = ranks[:, 6:9]
    gen = control[:, 3:6]
    d = gen.mean(axis=1, keepdims=True)
    state = np.c_[marker, marker * d]
    base = np.c_[clin, control, gen * control[:, 0:1]]
    i, j = np.triu_indices(6, k=1)
    richer = np.c_[clin, control, control[:, i] * control[:, j]]
    out = {
        "clinical": clin,
        "proliferation": np.c_[clin, control[:, :3]],
        "control": base,
        "extend": np.c_[base, marker[:, 0]],
        "main": np.c_[base, marker],
        "linked": np.c_[base, state],
        "richer": richer,
        "richer_linked": np.c_[richer, state],
    }
    if extra is not None:
        out["panel"] = np.c_[base, ranks[:, 9:]]
        out["panel_linked"] = np.c_[out["panel"], state]
    if weights is not None:
        out.update(
            state_models(
                base,
                marker[:, [1, 0]],
                d[:, 0],
                weights,
                ranks[:, 9:] if extra is not None else None,
            )
        )
    return out


def solve(x, y, train, test, penalty=0.03):
    if (
        not 0 < penalty <= 10
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid ridge input")
    if not len(train) or np.intersect1d(train, test).size:
        raise ValueError("Invalid split")
    z = x[train]
    mu = z.mean(axis=0)
    sd = z.std(axis=0)
    sd[sd < 1e-10] = 1
    a = (z - mu) / sd
    b = y[train]
    coef = np.linalg.solve(
        a.T @ a + len(a) * penalty * np.eye(a.shape[1]), a.T @ (b - b.mean())
    )
    return b.mean() + ((x[test] - mu) / sd) @ coef, coef / sd


def enzyme_weights(panels, cols=(0, 1)):
    """Nonnegative least squares for relative readings. Equal weight per panel."""
    if not panels or any(len(p) < 2 or p.shape[1] != 3 for p in panels):
        raise ValueError("Invalid panels")
    z = [calibrated(p, p) for p in panels]
    mix = np.vstack([p / np.sqrt(len(p) * len(z)) for p in z])
    y = mix[:, 2]
    if not cols or not set(cols) <= {0, 1}:
        raise ValueError("Predictor selection")
    candidates = [np.zeros(2)]
    for selected in ((0,), (1,), (0, 1)):
        if not set(selected) <= set(cols):
            continue
        x = mix[:, selected]
        q = np.linalg.solve(x.T @ x + 0.01 * np.eye(len(selected)), x.T @ y)
        if min(q) >= 0:
            weights = np.zeros(2)
            weights[list(selected)] = q
            candidates.append(weights)
    return min(
        candidates, key=lambda w: np.sum((mix[:, :2] @ w - y) ** 2) + 0.01 * w @ w
    )


def state_models(control, tel, damage, weights, panel=None):
    if (
        tel.shape != (len(control), 2)
        or len(weights) != 2
        or damage.shape != (len(control),)
    ):
        raise ValueError("Invalid state inputs")
    out = {}
    for key, z in [
        ("rna", tel[:, 0]),
        ("score", tel[:, 1]),
        ("activity", tel @ weights),
    ]:
        out[key] = np.c_[control, z]
        out[key + "_damage"] = np.c_[control, z, z * damage]
    if panel is not None:
        out["panel_activity"] = np.c_[out["activity_damage"], panel]
    return out


def risk_sets(disease, entry, stop, event, end):
    """Event rows by eligible people, using delayed entry and inclusive exit."""
    if not (
        np.isfinite(entry).all()
        and np.isfinite(stop).all()
        and (stop > entry).all()
        and np.isin(event, [0, 1]).all()
    ):
        raise ValueError("Invalid dates")
    case = np.flatnonzero((event == 1) & (stop <= end))
    time = stop[case, None]
    risk = (disease[case, None] == disease) & (entry < time) & (time <= stop)
    keep = risk.sum(axis=1) > 1
    return case[keep], risk[keep]


def fit_risk(x, case, risk, penalty):
    """Breslow partial likelihood. Rows with no alternative carry no information."""
    from scipy.optimize import minimize
    from scipy.sparse import csr_matrix

    if not len(case) or penalty <= 0:
        raise ValueError("Risk model cannot be fitted")
    center = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-10] = 1
    z = (x - center) / sd
    observed = z[case].mean(axis=0)
    mat = csr_matrix(risk, dtype=float)
    trans = mat.T

    def obj(b):
        v = z @ b
        shift = v.max()
        h = np.exp(v - shift)
        totals = mat @ h
        grad = (h * (trans @ (1 / totals))) @ z / len(case) - observed + penalty * b
        return np.log(totals).mean() + shift - observed @ b + penalty * 0.5 * (
            b @ b
        ), grad

    sol = minimize(
        obj,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-7, "ftol": 1e-13},
    )
    if not np.isfinite(sol.fun) or abs(sol.jac).max() > 1.0e-5:
        raise ValueError("Risk fit failed")
    return sol.x / sd
