"""Two-cohort forecasting and sensitivity analysis on disjoint changes."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_bridge as m

from .inputs import panel, read

HERE = Path(__file__).parent
PLAN = "1a1bd6a936fd32516bb4e11f951454c1ed9e6f14e2b1ca2224f65fe36bcff4ba"


def estimate(a, b, proxy, seed=6001, raw=False, counts=None, names=m.SPECS):
    left, right = a.designs(proxy, raw), b.designs(proxy, raw)
    w = a.weights(counts)
    y = a.rates(raw)[:, 2]
    pred, pick = {}, {}
    for k in names:
        pred[k], pick[k] = m.predict(left[k], right[k], y, a.person, w, seed)
    return pred, pick


def score(b, pred, raw=False, counts=None):
    y = b.rates(raw)[:, 2]
    w = b.weights(counts)
    return {k: float(w @ (y - v) ** 2) for k, v in {"zero": 0.0, **pred}.items()}


def gain(err):
    return {k: 100 * (1 - err[k] / err[j]) for k, j in m.COMPARE.items()}


def order(r):
    w = r.weights()

    def calc(v):
        rates = np.diff(m.transform(v, False), axis=1) / np.diff(r.times, axis=1)
        centered = rates - w @ rates
        cov = centered.T @ (w[:, None] * centered)
        return (cov[0, 1:] / np.sqrt(cov[0, 0] * cov.diagonal()[1:])).tolist()

    rng = np.random.default_rng(387)
    shuffled = [calc(rng.permuted(r.values, axis=1)) for _ in range(199)]
    return {
        "actual": calc(r.values),
        "shuffled": np.mean(shuffled, axis=0).tolist(),
        "band": np.percentile(shuffled, [2.5, 97.5], axis=0).tolist(),
    }


def sensitivity(a, b, proxy, seed=6001, raw=False):
    pred, _ = estimate(a, b, proxy, seed, raw)
    return gain(score(b, pred, raw))


def summarize(a):
    return {
        "people": a.size,
        "series": len(a.person),
        "median_years": np.median(np.diff(a.times, axis=1), axis=0).tolist(),
        "order": order(a),
    }


def build(folder, download=False, progress=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    keys, proxy, people = read(folder, download)
    a, b = [panel(r, keys) for r in people]
    pred, picks = estimate(a, b, proxy)
    loss = score(b, pred)
    main = gain(loss)
    d = {
        "plan": PLAN,
        "train": summarize(a),
        "test": summarize(b),
        "selection": picks,
        "loss": loss,
        "gain": main,
        "reverse": sensitivity(b, a, proxy),
        "raw": sensitivity(a, b, proxy, raw=True),
    }
    if progress:
        print("Point estimates", main, flush=True)
    for label, floor in [("lower", 0.001), ("higher", 0.01)]:
        aa, bb = [panel(r, keys, floor) for r in people]
        d[label] = sensitivity(aa, bb, proxy)
    d["omit"] = {}
    for g in np.argsort(-np.bincount(b.group))[:2]:
        mask = b.group != g
        w = b.weights() * mask
        w = w / w.sum()
        y = b.rates()[:, 2]
        d["omit"][keys[g]] = gain({k: float(w @ (y - v) ** 2) for k, v in pred.items()})
    seeds = [sensitivity(a, b, proxy, j) for j in range(6002, 6022)]
    d["seeds"] = {k: sum(s[k] > 0 for s in seeds) for k in main}
    rng = np.random.default_rng(7613)
    boot = []
    for _ in range(500):
        left, right = [
            np.bincount(rng.integers(q.size, size=q.size), minlength=q.size)
            for q in (a, b)
        ]
        test, _ = estimate(a, b, proxy, counts=left)
        boot.append(gain(score(b, test, counts=right)))
    d["uncertainty"] = {
        k: np.percentile([z[k] for z in boot], [2.5, 97.5, 0.5, 99.5]).tolist()
        for k in main
    }
    if progress:
        print("Resampling complete", flush=True)
    names = ("proxy", "linked")
    null = []
    for _ in range(499):
        shuffled, _ = estimate(a, b, rng.permutation(proxy), names=names)
        null.append(gain({**loss, **score(b, shuffled)}))
    d["tails"] = {k: (1 + sum(z[k] >= main[k] for z in null)) / 500 for k in names}
    d["passes"] = {
        k: main[k] >= 5
        and min(
            d["uncertainty"][k][2],
            d["raw"][k],
            d["reverse"][k],
            d["lower"][k],
            d["higher"][k],
        )
        > 0
        and d["seeds"][k] >= 18
        and d["tails"].get(k, 0) < 0.05
        for k in main
    }
    return d
