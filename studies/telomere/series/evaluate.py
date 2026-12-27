"""Aggregate-only evaluation of forecast and timing evidence."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_series as model

from .sources import HERE, NAMES, read

PLAN = "5f9100a5e4c6e5b184840b825fab65efe32d3fb279523a41b9c1c503c2b97eca"


def check():
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")


def panel(data, j=0, n=4, function=False):
    rows = []
    for a in data:
        b = a[np.isfinite(a[:, 4 + j])][:n]
        if len(b) == n and (not function or np.isfinite(b[:2, -4:]).all()):
            rows.append(b)
    v = np.stack(rows)
    return v[:, 0, 0], v[:, :, 1], v[:, :, 2], v[:, 0, 3], v[:, :, 4 + j], v[:, :2, -4:]


def weights(groups, count, seed):
    fam, inv = np.unique(groups, return_inverse=True)
    n = len(fam)
    rows = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, count)
    return np.vstack((np.ones(n), rows))[:, inv]


def band(x):
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]


def summary(p, seed, mode="log"):
    g, t, waves, sex, v, _ = p
    y = np.log(v) if mode != "raw" else v
    dt = np.diff(t, axis=1)
    r = np.diff(y, axis=1)
    if mode != "difference":
        r = r / dt
    w = weights(g, 2000, seed)
    cor = model.age_correlation(t[:, 0] - 65, r, w)
    adj = []
    for j in range(1, r.shape[1]):
        z = model.residual(model.block(t, sex, waves, j + 2), r[:, [0, j]], w[0])
        adj.append(float(np.corrcoef(z.T)[0, 1]))
    out = {
        "people": len(t),
        "families": len(np.unique(g)),
        "median_gaps": np.median(dt, 0).tolist(),
        "age": [band(v) for v in cor.T],
        "adjusted": adj,
        "expected": float(
            model.timing(dt if mode != "difference" else np.ones_like(dt), w[0])
        ),
    }
    if r.shape[1] >= 3:
        out["gap"] = band(cor[:, -1] - cor[:, 0])
    return out


def simulation(t):
    rng = np.random.default_rng(5858)

    def row(personal):
        y = rng.normal(size=(2000, *t.shape)) + personal * (t - t[:, 0:1])
        r = np.diff(y, axis=2) / np.diff(t, axis=1)
        z = r - r.mean(1, keepdims=True)
        z /= np.sqrt((z**2).sum(1, keepdims=True))
        return np.mean((z[:, :, :1] * z[:, :, 1:]).sum(1), axis=0).tolist()

    return {
        "noise": row(0.0),
        "personal": row(rng.normal(0, 0.20, size=(2000, len(t), 1))),
    }


def run(folder, download=False):
    check()
    data = read(folder, download)
    main = panel(data)
    g, t, _, _, v, _ = main
    if len(t) != 163 or len(np.unique(g)) != 131:
        raise ValueError("Wrong eligibility")
    w = weights(g, 2000, 5800)
    slope, diffusion = model.paired_moments(t, np.log(v), w)
    return {
        "plan": PLAN,
        "US": model.PUBLISHED,
        "main": summary(main, 5800),
        "raw": summary(main, 5800, "raw"),
        "difference": summary(main, 5800, "difference"),
        "three": summary(panel(data, n=3), 5801),
        "five": summary(panel(data, n=5), 5802),
        "signed_slope": band(slope),
        "signed_diffusion": band(diffusion),
        "simulated": simulation(t),
        "indicators": {
            k: summary(panel(data, j), 5810 + j, "raw")
            for j, k in enumerate(NAMES)
            if j
        },
    }
