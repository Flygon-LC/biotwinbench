"""Project a blood marker combination between studies. No participant state is stored."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

PENALTIES = (0.001, 0.01, 0.1, 1.0)
BLOCKS = {"T": [7], "C": [8, 9, 10, 11], "G": [11], "D": [12], "B": list(range(13, 19))}


def groups(group, n=5, seed=3833):
    unique, ix = np.unique(group, return_inverse=True)
    if len(unique) < n:
        raise ValueError("too few groups")
    return (np.random.default_rng(seed).permutation(len(unique)) % n)[ix]


def norm(x):
    sd = x.std(0)
    return x.mean(0), np.where(sd > 1e-10, sd, 1.0)


def age_terms(x):
    a = (x[:, 0] - 65) / 10
    s = x[:, 1]
    return np.column_stack([a, a * a, s, a * s])


def design(x, key="", rich=False):
    ids = [4, 5, 6] + [i for code in key for i in BLOCKS[code]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate predictors")
    b = age_terms(x)
    lab = x[:, ids]
    terms = [b, x[:, 2:4], lab]
    if rich:
        terms.extend([lab**2, lab * b[:, 0:1]])
    return np.column_stack(terms)


def logit(z, y, lam):
    h = np.column_stack([np.ones(len(y)), z])
    reg = np.eye(h.shape[1]) * lam * len(h)
    reg[0, 0] = 0
    beta = np.zeros(h.shape[1])
    for _ in range(60):
        p = expit(h @ beta)
        g = h.T @ (p - y) + reg @ beta
        if np.max(abs(g)) < 1e-8:
            return beta
        d = np.linalg.solve(h.T @ ((p * (1 - p))[:, None] * h) + reg, g)
        beta -= d / max(1, np.max(abs(h @ d)) / 4)
    raise ValueError("non-convergence")


@dataclass
class Risk:
    center: np.ndarray
    sd: np.ndarray
    coef: object
    key: str
    mode: str

    def predict(self, x):
        z = (design(x, self.key, self.mode == "rich") - self.center) / self.sd
        if self.mode == "tree":
            return self.coef.predict_proba(z)[:, 1]
        return expit(self.coef[0] + z @ self.coef[1:])


def fit(x, y, key, mode, lam):
    z = design(x, key, mode == "rich")
    mean, sd = norm(z)
    zz = (z - mean) / sd
    if mode == "tree":
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_leaf_nodes=lam,
            learning_rate=0.06,
            max_iter=65,
            min_samples_leaf=30,
            l2_regularization=1,
            early_stopping=False,
            random_state=1,
        ).fit(zz, y)
    elif mode in ("plain", "rich"):
        model = logit(zz, y, lam)
    else:
        raise ValueError("mode")
    return Risk(mean, sd, model, key, mode)


def train(x, y, fold, key, mode):
    grid = (3, 7) if mode == "tree" else PENALTIES

    def score(lam):
        loss = 0.0
        for j in np.unique(fold):
            tr = fold != j
            p = fit(x[tr], y[tr], key, mode, lam).predict(x[~tr])
            loss += np.sum((p - y[~tr]) ** 2)
        return loss

    lam = min(grid, key=score)
    return fit(x, y, key, mode, lam), lam


def residuals(x, m, tr):
    h = np.column_stack([np.ones(len(x)), age_terms(x)])
    beta = np.linalg.lstsq(h[tr], m[tr], rcond=None)[0]
    rem = m - h @ beta
    center, sd = norm(rem[tr])
    return (rem - center) / sd


def directions(x, y):
    """Use only US data. Transfer coefficients in age- and sex-residual SD units."""
    m = residuals(x, x[:, 7:12], np.ones(len(x), bool))
    base = design(x)
    a, b = norm(base)
    out = {}
    for k in [0, 1]:
        z = np.column_stack([(base - a) / b, m[:, k:]])
        out["clock" if k else "combined"] = logit(z, y, 0.01)[-(5 - k) :]
    c = m[:, 1:]
    out["ratio"] = np.linalg.solve(c.T @ c + 0.01 * len(c) * np.eye(4), c.T @ m[:, 0])
    return out


def inputs(panel, axis, train, quadratic):
    b = np.column_stack([age_terms(panel.trend), panel.trend[:, 2], panel.history])
    if quadratic:
        i, j = np.triu_indices(b.shape[1])
        b = np.column_stack([b, b[:, i] * b[:, j]])
    m = residuals(panel.trend, panel.blood, train)
    z = m[:, 1:]
    extras = {
        "clock": z @ axis["clock"],
        "ratio": z @ axis["ratio"],
        "clocks": z,
        "grim": z[:, 3],
    }
    if panel.history.shape[1] == 4:
        extras.update({"combined": m @ axis["combined"], "ts": m[:, 0], "both": m})
    return {"history": b, **{k: np.column_stack([b, v]) for k, v in extras.items()}}


def path(x, y, tr, te):
    center, sd = norm(x[tr])
    h = (x[tr] - center) / sd
    avg = y[tr].mean(0)
    coef = np.linalg.solve(
        h.T @ h
        + np.array((*PENALTIES, 10.0))[:, None, None] * len(h) * np.eye(x.shape[1]),
        (h.T @ (y[tr] - avg))[None],
    )
    return ((x[te] - center) / sd) @ coef + avg


def forecast(panel, axis, quadratic=False):
    p = {}
    outer = groups(panel.group)
    y = panel.y
    for j in range(5):
        train = outer != j
        inner = groups(panel.group[train], 4, 128 + j)
        losses = {}
        for v in range(4):
            tr = train.copy()
            tr[train] = inner != v
            test = train & ~tr
            for key, x in inputs(panel, axis, tr, quadratic).items():
                loss = np.sum((path(x, y, tr, test) - y[test]) ** 2, axis=1)
                losses[key] = losses.get(key, 0) + loss
        for key, x in inputs(panel, axis, train, quadratic).items():
            hat = path(x, y, train, ~train)
            select = np.argmin(losses[key], axis=0)
            p.setdefault(key, np.empty_like(y))[~train] = hat[
                select, :, np.arange(y.shape[1])
            ].T
    return p


def adjusted(h, c, y, train):
    """Fit common background for assay and clock levels. Do not use any test outcomes."""
    h = np.column_stack([np.ones(len(y)), h])
    v = np.column_stack([c, y])
    beta = np.linalg.lstsq(h[train], v[train], rcond=None)[0]
    mean = h @ beta
    sd = (v[train] - mean[train]).std(0)
    if np.any(sd <= 1.0e-12):
        raise ValueError("constant residual")
    return (
        (c - mean[:, :-1]) / sd[:-1],
        (y[train] - mean[train, -1]) / sd[-1],
        mean[:, -1],
        sd[-1],
    )


def marker_rules(clock, target):
    """Weights in residual SD units for each pair, and all four clocks."""
    from itertools import combinations

    rules = {}
    for a, b in combinations(range(4), 2):
        z = np.eye(clock.shape[1])[a] - np.eye(clock.shape[1])[b]
        col = clock @ z
        rules[str(a) + str(b)] = z * (col @ target) / (col @ col)
    x = clock[:, :4]
    w = np.linalg.solve(x.T @ x + len(x) * 0.01 * np.eye(4), x.T @ target)
    rules["all"] = np.pad(w, (0, clock.shape[1] - 4))
    if clock.shape[1] == 5:
        s = clock[:, 4]
        rules["dnam"] = np.eye(5)[4] * (s @ target) / (s @ s)
    return rules
