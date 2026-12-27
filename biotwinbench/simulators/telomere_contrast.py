"""Predict paired measurements and compare recorded survival within projects."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def blocks(names):
    return {k: np.flatnonzero(names == k) for k in np.unique(names)}


def weights(groups, n, rng=None):
    w = np.zeros(n)
    for s in groups.values():
        w[s] = (
            1 / len(s)
            if rng is None
            else np.bincount(rng.integers(len(s), size=len(s)), minlength=len(s))
            / len(s)
        )
    return w / len(groups)


def standard(a, w):
    center = w @ a
    scale = np.sqrt(w @ np.square(a - center))
    return (a - center) / np.where(scale < 1e-8, 1.0, scale)


def features(d, w, clinical=False):
    x = d["basic"].copy()
    keep = np.isfinite(x[:, 0])
    x[~keep, 0] = w[keep] @ x[keep, 0] / sum(w[keep])
    x = standard(x, w)
    host = standard(d["host"], w)
    base = np.column_stack([x, d["stage"]]) if clinical else x
    genome = np.column_stack([base, d["signature"]])
    full = np.column_stack([genome, d["flags"]])
    without = {"basic": base, "genome": genome, "context": full}
    if clinical:
        y = standard(d["tumor"], w)
        return {
            **without,
            "tumor": np.c_[full, y],
            "host": np.c_[full, host],
            "ratio": np.c_[full, d["tumor"] - d["host"]],
            "both": np.c_[full, y, host],
            "interact": np.c_[
                full, y, host, x[:, [3, 6]] * host[:, None], x[:, [3, 6]] * y[:, None]
            ],
        }
    quad = np.c_[full, x**2]
    return {
        **without,
        "matched": np.c_[full, host],
        "age_pair": np.c_[x[:, :3], host],
        "alone": host[:, None],
        "no_flags": np.c_[genome, host],
        "quadratic": quad,
        "interaction": np.c_[quad, host, x * host[:, None]],
    }


class Content:
    def __init__(self, d, side):
        self.data = d
        self.y = d["tumor"]
        self.train = {
            k: s for k, s in blocks(d["project"]).items() if d["side"][s[0]] != side
        }
        self.test = {
            k: s for k, s in blocks(d["project"]).items() if d["side"][s[0]] == side
        }
        if set(self.train) & set(self.test) or any(
            len(set(d["side"][s])) != 1
            for s in [*self.train.values(), *self.test.values()]
        ):
            raise ValueError("Project overlap")
        self.hm = np.eye(len(np.unique(d["hist"])))[
            np.unique(d["hist"], return_inverse=True)[1]
        ]

    def predict(self, rng=None, penalty=0.1, models=None):
        w = weights(self.train, len(self.y), rng)
        mass = w @ self.hm
        if min(mass) <= 0:
            raise ValueError("Unsupported type")
        mean = (self.hm.T * w) / mass[:, None]
        center = self.hm @ (mean @ self.y)
        pred = {"histology": center, "copy": self.data["host"]}
        for k, x in features(self.data, w).items():
            if models is not None and k not in models:
                continue
            x = standard(x, w)
            z = x - self.hm @ (mean @ x)
            beta = np.linalg.solve(
                (z.T * w) @ z + penalty * np.eye(z.shape[1]),
                (z.T * w) @ (self.y - center),
            )
            pred[k] = center + z @ beta
        return pred

    def errors(self, p, rng=None, subset=None):
        out = {}
        for key, s in self.test.items():
            if subset is not None:
                s = s[subset[s]]
            if len(s) < 10:
                continue
            if rng is not None:
                s = rng.choice(s, len(s))
            err = np.array([v[s] - self.y[s] for v in p.values()])
            out[key] = (np.var(err, axis=1), np.mean(err**2, axis=1))
        return out


def pairs(d, idx, clock):
    t = d[clock][idx]
    i, j = np.where((t[:, None] < t[None, :]) & (d["event"][idx, None] == 1))
    return idx[i], idx[j]


def pairweight(groups, w):
    rows = []
    for a, b in groups.values():
        q = w[a] * w[b]
        if q.sum() > 0:
            rows.append((a, b, q / q.sum()))
    if len(groups) != len(rows):
        raise ValueError("Project without comparisons")
    a, b, p = (np.concatenate(v) for v in zip(*rows, strict=True))
    return a, b, p / len(groups)


def logistic(x, pair, penalty=0.1):
    a, b, w = pair

    def value(beta):
        scores = x @ beta
        diff = scores[b] - scores[a]
        f = w @ np.logaddexp(0, diff) + 0.5 * penalty * (beta @ beta)
        g = w * expit(diff)
        grad = np.bincount(b, g, len(x)) - np.bincount(a, g, len(x))
        return f, x.T @ grad + penalty * beta

    fit = minimize(
        value,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 250},
    )
    if not fit.success and max(abs(fit.jac)) > 1e-5:
        raise ValueError("Poor convergence")
    return x @ fit.x


def score(z, pair):
    a, b, w = pair
    gap = z[a] - z[b]
    return np.array([w @ np.logaddexp(0, -gap), w @ ((gap > 0) + 0.5 * (gap == 0))])


class Ordering:
    def __init__(self, data, side, clock="time"):
        eligible = (data[clock] > 0) & (data["event"] >= 0)
        counts = {
            h: np.bincount(
                data["side"][s],
                weights=eligible[s] * (data["event"][s] == 1),
                minlength=2,
            )
            for h, s in blocks(data["hist"]).items()
        }
        ok = eligible & np.isin(
            data["hist"], [k for k, v in counts.items() if min(v) >= 10]
        )
        d = self.data = {k: v[ok] for k, v in data.items()}
        self.train, self.test = (
            {k: s for k, s in blocks(d["project"]).items() if d["side"][s[0]] == j}
            for j in (1 - side, side)
        )
        self.train_pairs, self.test_pairs = (
            {k: pairs(d, s, clock) for k, s in groups.items()}
            for groups in (self.train, self.test)
        )

    def fit(self, rng=None, penalty=0.1, models=None):
        n = len(self.data["event"])
        w = weights(self.train, n, rng)
        a = pairweight(self.train_pairs, w)
        b = pairweight(self.test_pairs, weights(self.test, n, rng))
        pred = {
            k: logistic(standard(x, w), a, penalty)
            for k, x in features(self.data, w, True).items()
            if models is None or k in models
        }
        return pred, {k: score(z, b) for k, z in pred.items()}


def mixture(d, w, shared=False, penalty=0.1):
    """Fit observed bulk content, with the measured control as a mixture component."""
    train = w > 0
    wt = w[train]
    a = features(d, w)
    x = standard(a["matched" if shared else "context"], w)
    purity, ploidy = d["basic"][:, 3:5].T
    if min(purity) <= 0 or max(purity) > 1 or min(ploidy) <= 0:
        raise ValueError("Invalid composition")
    q = 2 * (1 - purity) / (2 * (1 - purity) + purity * ploidy)
    host = np.exp2(d["host"]) * q
    types = np.unique(d["hist"][train])
    indicator = (d["hist"][:, None] == types).astype(float)
    indicator[indicator.sum(axis=1) == 0] = 1 / len(types)
    design = np.column_stack([indicator, x])
    m = design[train]
    y = d["tumor"][train]
    reg = np.r_[np.zeros(len(types)), np.full(x.shape[1], penalty)]

    def obj(beta):
        tumor = (1 - q[train]) * np.exp2(m @ beta)
        total = host[train] + tumor
        residual = np.log2(total) - y
        return 0.5 * (wt @ (residual**2) + reg @ (beta**2)), m.T @ (
            wt * residual * tumor / total
        ) + reg * beta

    result = minimize(
        obj,
        np.r_[np.full(len(types), wt @ y), np.zeros(x.shape[1])],
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500},
    )
    if max(abs(result.jac)) > 1e-5:
        raise ValueError("Mixture fit failed")
    return np.log2(host + (1 - q) * np.exp2(design @ result.x))
