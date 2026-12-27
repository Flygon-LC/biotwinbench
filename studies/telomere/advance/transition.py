"""Post-score checks of state persistence in a single hospital."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_advance as m

from . import evaluate as e
from . import sources as s

PLAN = "2fb6d470ba2207ae756d52586fd2492e0eef18376ae038ed02457b59377e83de"


def solve(d, counts, target=3, weight=None):
    _, k, x = d[:, :3].T
    y = d[:, target]
    v, t = m.encode(x, 4), m.encode(y, 4)
    if weight is None:
        weight = np.ones(len(x))
    p = {}
    p["global"], p["markers"] = m.external(counts, k)
    p["pooled"], p["local_mean"] = m.pooled_retention(v, t, weight)
    p["state"] = m.by_state(x, y, weight)
    rates = {}
    for base, method in [("markers", "update"), ("global", "common")]:
        prior = p[base]
        fitted, r = m.retain(v, t, prior, weight)
        p[method] = fitted
        rates[method] = r
        a = []
        b = []
        for label, cols in [("alt", [1, 3]), ("tel", [2, 3])]:
            u, w, h = [z[:, cols].sum(1, keepdims=True) for z in (v, t, prior)]
            q, r2 = m.retain(u, w, h, weight)
            rates[method + "_" + label] = r2
            a.append(q[:, 0])
            b.append(fitted[:, cols].sum(1))
        p[method + "_separate"] = m.independent(*a)
        p[method + "_product"] = m.independent(*b)
    return t, p, rates


def ratios(d, counts, w):
    t, p, _ = solve(d, counts, weight=w)
    err = {k: w @ m.brier(t, x) for k, x in p.items()}
    return {
        k: 100 * (1 - err["update"] / err[k])
        for k in [
            "markers",
            "common",
            "pooled",
            "state",
            "update_separate",
            "update_product",
        ]
    }


def resample(d, counts, reps=2000):
    n = len(d)
    rng = np.random.default_rng(5606)
    rates = ratios(d, counts, np.ones(n))
    scores = {k: [] for k in rates}
    for _ in range(reps):
        draws = rng.multinomial(counts.sum(), counts.ravel() / counts.sum()).reshape(
            4, 4
        )
        w = rng.multinomial(n, np.ones(n) / n)
        for k, v in ratios(d, draws, w).items():
            scores[k].append(v)
    return {k: [v, *np.percentile(scores[k], [2.5, 97.5])] for k, v in rates.items()}


def checks(d, counts, target=3):
    t, p, rates = solve(d, counts, target)
    y, other, _ = e.forecast(d, target)
    np.testing.assert_allclose(p["state"], other["state"], atol=1e-9)
    np.testing.assert_array_equal(t, y)
    u = m.inputs(d[:, 2], d[:, 0], d[:, 1])
    p["markers_hist"] = m.nested(m.design(u, "histology" + e.MARK), y)
    p["hist_state"] = other["base"]
    p["full"] = other["full"]
    err = {k: m.brier(y, a) for k, a in p.items()}
    comparisons = {
        "update": list(set(err) - {"update"}),
        "pooled": ["local_mean"],
        "common": ["global", "common_product", "common_separate"],
        "full": ["markers_hist"],
    }
    out = {
        "scores": {k: v.mean() for k, v in err.items()},
        "rates": {k: [v.mean(), v.min(), v.max()] for k, v in rates.items()},
    }
    for h, refs in comparisons.items():
        out[h] = {k: e.compare(err[k], err[h]) for k in refs}
    for label, cols in [("alt", [1, 3]), ("tel", [2, 3])]:
        out[label] = e.compare(
            *[
                np.square((p[k] - y)[:, cols].sum(1))
                for k in ["markers", "update_separate"]
            ]
        )
    return out


def sensitivity(d, counts, reps=999):
    h, k, x, y = d[:, :4].T
    _, prior = m.external(counts, k)
    t = m.encode(y, 4)

    def loss(values):
        p, _ = m.retain(m.encode(values, 4), t, prior)
        return np.mean(m.brier(t, p))

    base = m.brier(t, prior).mean()
    score = loss(x)
    changes = [
        100 * (1 - loss(x ^ (np.arange(len(d)) == j).astype(int) * bit) / base)
        for j in range(len(d))
        for bit in (1, 2)
    ]
    out = {"flip_range": [min(changes), max(changes)]}
    rng = np.random.default_rng(5607)
    for label, held in [("pair", 0), ("alt", 2), ("tel", 1)]:
        strata = h * 16 + k * 4 + (x & held)
        groups = [np.flatnonzero(strata == c) for c in np.unique(strata)]
        groups = [g for g in groups if len(set(x[g])) > 1]
        scores = []
        for _ in range(reps):
            v = x.copy()
            for g in groups:
                v[g] = rng.permutation(x[g])
            scores.append(loss(v))
        out[label] = {
            "movable": sum(map(len, groups)),
            "draws": reps,
            "as_good": int(sum(v <= score + 1e-12 for v in scores)),
        }
    return out


def run(folder, download=False):
    if sha256((s.HERE / "TRANSITION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    pdf = s.verify(folder, download)
    d = s.longitudinal(s.image(pdf, 11))
    counts = s.diagnostic(s.image(pdf, 5))
    return {
        "plan": PLAN,
        "second": checks(d, counts),
        "last": checks(d, counts, 4),
        "pairs": checks(d[d[:, 5] == 2], counts),
        "resampled": resample(d, counts),
        "sensitivity": sensitivity(d, counts),
    }
