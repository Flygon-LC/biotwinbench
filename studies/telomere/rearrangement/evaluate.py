"""Refit reciprocal comparisons on the two public CLL cohorts."""

import numpy as np

from biotwinbench.simulators import telomere_rearrangement as m

from . import sources


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (int, str, bool)):
        return x
    if not np.isfinite(x):
        raise ValueError("Nonfinite")
    return round(float(x), 7)


def gain(a, b):
    return 100 * (1 - a / b)


PAIRS = [
    ("both", "host"),
    ("both", "base"),
    ("both", "tumor"),
    ("both", "zero"),
    ("link", "both"),
    ("link", "alone"),
    ("flex_link", "flex"),
]


def comparisons(v):
    return {a + "_vs_" + b: gain(v[a], v[b]) for a, b in PAIRS}


def primary(src, dst, seed):
    rng = np.random.default_rng(seed)
    features = {k: (src.features(k), dst.features(k)) for k in m.MODES}

    def run(w, v, main=False):
        errors = {"zero": dst.y**2}
        scores = {}
        out = {}
        for k, (x, y) in features.items():
            b, p = m.ridge(x, src.y, w, src.folds)
            pred = m.predict(b, y)
            errors[k] = (pred - dst.y) ** 2
            if main:
                scores[k] = {"p": p, "c": m.concordance(dst.y, pred), "b": b}
        mse = {k: float(e @ v / v.sum()) for k, e in errors.items()}
        difference = comparisons(mse)
        if not main:
            return list(difference.values())
        for k, vals in errors.items():
            out[k] = vals.sum() - vals
        return {
            "n": dst.n,
            "mse": mse,
            "models": scores,
            "gains": difference,
            "minimum": {k: float(np.min(a)) for k, a in comparisons(out).items()},
        }

    def draw(n):
        return rng.multinomial(n, np.ones(n) / n)

    one = np.ones(src.n)
    result = run(one, np.ones(dst.n), True)
    boot = [run(draw(src.n), draw(dst.n)) for _ in range(2000)]
    result["ranges"] = dict(
        zip(result["gains"], np.quantile(boot, [0.025, 0.975], axis=0).T, strict=True)
    )
    count = 1
    for _ in range(999):
        x = src.features("both", shuffle=src.permutation(rng))
        y = dst.features("both", shuffle=dst.permutation(rng))
        coef, _ = m.ridge(x, src.y, one, src.folds)
        count += int(
            np.mean((dst.y - m.predict(coef, y)) ** 2) <= result["mse"]["both"] + 1e-12
        )
    result["tail"] = count / 1000
    result["sensitivity"] = {}
    for p in [0.03, 1.0]:
        diff = {}
        for k in ["both", "host"]:
            x, y = features[k]
            b, _ = m.ridge(x, src.y, one, src.folds, p)
            diff[k] = np.mean((dst.y - m.predict(b, y)) ** 2)
        result["sensitivity"][str(p)] = gain(diff["both"], diff["host"])
    return result


def study(uk, es):
    a, b = m.Batch(uk, "uk"), m.Batch(es, "spain")
    result = {"plan": sources.LOCK}
    for label, source, target, seed in [("spain", a, b, 2641), ("uk", b, a, 2642)]:
        out = primary(source, target, seed)
        local = {
            key: np.mean((m.within(target, key) - target.y) ** 2)
            for key in ("base", "host", "both", "tumor", "link")
        }
        out["local_mse"] = local
        out["local_gain"] = gain(local["both"], local["host"])
        result[label] = out
        print("Refitted", label, flush=True)
    for key, opts in [("assay", {"alt": True}), ("cna", {"cna": True})]:
        alt = m.Batch(uk, "uk", **opts)
        result[key] = {}
        for label, src, dst in [("uk", b, alt), ("spain", alt, b)]:
            err = {}
            for k in ["both", "host"]:
                coef, _ = m.ridge(src.features(k), src.y, np.ones(src.n), src.folds)
                err[k] = np.mean((dst.y - m.predict(coef, dst.features(k))) ** 2)
            result[key][label] = gain(err["both"], err["host"])
    return clean(result)
