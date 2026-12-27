"""Cross-site paired-expression and censored outcome models, outside official scoring."""

import numpy as np
from scipy.stats import rankdata

SHELTER = ["TERF1", "TERF2", "TERF2IP", "POT1", "TINF2", "ACD"]
POL = ["POLE", "POLD1"]
MODULES = [
    g.split()
    for g in (
        "PCNA MKI67 MCM2 AURKA TOP2A CCNB1",
        "ALB TTR APOA1 APOB CYP3A4 FGA",
        "COL1A1 COL3A1 ACTA2 TIMP1",
        "TERT",
    )
]
GENES = SHELTER + POL + [g for block in MODULES for g in block]


def normalize(a, b):
    if (
        a.ndim != 2
        or not len(a)
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid paired features")
    m = a.mean(0)
    sd = a.std(0)
    sd = np.where(sd > 1e-10, sd, 1)
    return (a - m) / sd, (b - m) / sd


def ranks(v):
    z = rankdata(v, axis=0)
    if not np.isfinite(z).all():
        raise ValueError("Missing measurement")
    return (z - z.mean(0)) / np.maximum(z.std(0), 1e-10)


def summaries(v):
    if v.shape[1:] != (2, len(GENES)):
        raise ValueError("Bad panel shape")
    z = ranks(v)
    blocks = np.stack(
        [
            z[:, :, [GENES.index(g) for g in group]].mean(2)
            for group in MODULES + [POL, SHELTER]
        ],
        axis=2,
    )
    return z, blocks


def panel(summary, poly):
    z, means = summary
    s = z[:, 1, :6]
    fixed = means[:, 0, :4]
    if poly:
        # Exclude the whole polymerase module on the target side.
        return (
            z[:, 0, 6:8],
            np.c_[fixed, z[:, 0, :6]],
            np.c_[means[:, 1, :4], z[:, 1, 6:8]],
            s,
        )
    return z[:, 0, :6], means[:, 0, :5], means[:, 1, :5], s


def predict(source, target, extra=None, penalty=0.1, full=True):
    """A separate source-only fit per masked transcript. No test labels in any fit."""
    if not penalty > 0:
        raise ValueError("Need positive ridge")
    y, x, c, s = source
    Y, X, C, S = target
    if extra is not None:
        s, S = extra
    out = {}
    for j in range(y.shape[1]):
        # The target's own column is always absent from the corresponding design.
        u = np.column_stack((x, np.delete(y, j, 1)))
        v = np.column_stack((X, np.delete(Y, j, 1)))

        def fit(key, train, test, j=j):
            a, b = normalize(train, test)
            beta = np.linalg.solve(
                a.T @ a + len(a) * penalty * np.eye(a.shape[1]),
                a.T @ (y[:, j] - y[:, j].mean()),
            )
            out.setdefault(key, []).append(b @ beta + y[:, j].mean())

        if full:
            fit("tumor", u, v)
        u, v = np.c_[u, c], np.c_[v, C]
        if full:
            fit("context", u, v)
            if y.shape[1] == 6:
                fit("same", np.c_[u, s[:, j]], np.c_[v, S[:, j]])
                fit("other", np.c_[u, np.delete(s, j, 1)], np.c_[v, np.delete(S, j, 1)])
        fit("paired", np.c_[u, s], np.c_[v, S])
    return {k: np.column_stack(z) for k, z in out.items()}


class Risk:
    """Negative log partial likelihood relative to equal odds at each event."""

    def __init__(self, time, status, horizon=5):
        if (
            time.ndim != 1
            or time.shape != status.shape
            or not np.isfinite(time).all()
            or np.any(time <= 0)
            or not np.isin(status, [0, 1]).all()
        ):
            raise ValueError("Invalid endpoint")
        risk = time[:, None] <= time
        self.event = np.flatnonzero(
            (status == 1) & (time <= horizon) & (risk.sum(1) > 1)
        )
        self.mask = risk[self.event]
        self.later = time[self.event, None] < time
        self.size = self.mask.sum(1)

    def terms(self, z):
        if not len(self.event):
            raise ValueError("No informative events")
        u = np.where(self.mask, z, -np.inf)
        m = u.max(1)
        r = np.exp(u - m[:, None])
        d = r.sum(1)
        return np.mean(m + np.log(d / self.size) - z[self.event]), r / d[:, None]

    def order(self, z):
        if not self.later.any():
            return None
        diff = (z[self.event, None] - z)[self.later]
        return ((diff > 0) + 0.5 * (diff == 0)).mean()

    def fit(self, x, penalty):
        if penalty <= 0:
            raise ValueError("Positive penalty required")
        b = np.zeros(x.shape[1])
        for _ in range(40):
            loss, p = self.terms(x @ b)
            mu = p @ x
            grad = (mu - x[self.event]).mean(0) + penalty * b
            if abs(grad).max() < 1e-8:
                return b
            h = (x.T * p.mean(0)) @ x - mu.T @ mu / len(mu) + penalty * np.eye(len(b))
            diff = np.linalg.solve(h, grad)
            for _ in range(32):
                v = b - diff
                if (
                    self.terms(x @ v)[0] + 0.5 * penalty * (v @ v)
                    <= loss + 0.5 * penalty * (b @ b) + 1e-13
                ):
                    break
                diff *= 0.5
            else:
                raise ValueError("Newton step failed")
            b = v
        raise ValueError("Cox fit failed")


def designs(x, modules):
    t, n = modules[:, 0], modules[:, 1]
    tumor = np.c_[x, t]
    return {
        "clinical": x,
        "tumor": tumor,
        "context": np.c_[tumor, n[:, :-1]],
        "paired": np.c_[tumor, n],
        "product": np.c_[tumor, n, t[:, -1] * n[:, -1]],
    }


def survival(train, test, penalty=0.1):
    a, src = train
    b, _ = test
    pred = {}
    for k in a:
        x, z = normalize(a[k], b[k])
        pred[k] = z @ src.fit(x, penalty)
    return pred
