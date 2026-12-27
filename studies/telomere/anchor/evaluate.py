"""Transfer an age-adjusted covariance pattern, and test a fifth cell measurement."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_anchor import CELLS, link, local, rule, scatter

from .sources import load

METHODS = {
    "linked": ("NK", "BG"),
    "reliability": (),
    "nk": ("NK",),
    "mb": ("MB",),
    "bg": ("BG",),
    "mb_bg": ("MB", "BG"),
}


def rules(c):
    out = {name: rule(link(c, edges)[0]) for name, edges in METHODS.items()}
    out.update(
        average=(1 - np.eye(5)) / 4,
        full=rule(c),
        shrink=rule(c * (0.95 + 0.05 * np.eye(5))),
        ols=rule(c, False),
        ridge=rule(c + 0.05 * np.eye(5), False),
    )
    return out


def assignments():
    for a, b in combinations(combinations(CELLS, 2), 2):
        if not set(a) & set(b):
            yield ("".join(a), "".join(b))


def loss(error, raw=False):
    if raw:
        return (error**2).mean((-2, -1))
    return 2 * error.var(axis=-2, ddof=1).mean(-1)


def gain(a, b):
    return 100 * (1 - a / b)


def errors(c, x, fixed):
    e = {name: x @ b.swapaxes(-1, -2) - x for name, b in rules(c).items()}
    e.update(fixed)
    four = rule(link(c[..., :4, :4], ("NK",))[0])
    e["four"] = x[..., :4] @ four.swapaxes(-1, -2) - x[..., :4]
    return e


def compare(e, raw=False):
    v = {k: loss(z, raw) for k, z in e.items()}
    out = {k: gain(v["linked"], l) for k, l in v.items() if k not in ("linked", "four")}
    out["nk_over_mb"] = gain(v["nk"], v["mb"])
    out["add_g"] = gain(loss(e["linked"][..., :4], raw), v["four"])
    out["predict_g"] = gain(
        loss(e["linked"][..., 4:], raw), loss(e["nk"][..., 4:], raw)
    )
    return out


def report(sheets, x, n=5000):
    fixed = {k: v - x for k, v in local(x).items()}
    c = scatter(*sheets)
    e = errors(c, x, fixed)
    comparisons = [compare(e, raw) for raw in (False, True)]
    draws = [{k: [] for k in scores} for scores in comparisons]
    rng = np.random.default_rng(783651)
    for start in range(0, n, 100):
        size = min(100, n - start)
        cs = scatter(*(s[rng.integers(len(s), size=(size, len(s)))] for s in sheets))
        ids = rng.integers(len(x), size=(size, len(x)))
        es = errors(cs, x[ids], {k: v[ids] for k, v in fixed.items()})
        for raw, store in zip((False, True), draws, strict=True):
            for k, v in compare(es, raw).items():
                store[k].extend(v)
    intervals = [
        {
            k: [float(v), *np.percentile(d[k], [2.5, 97.5]).tolist()]
            for k, v in scores.items()
        }
        for scores, d in zip(comparisons, draws, strict=True)
    ]
    ranking = {
        "/".join(edges): float(loss(x @ rule(link(c, edges)[0]).T - x))
        for edges in assignments()
    }
    rank = sum(v <= loss(e["linked"]) + 1e-12 for v in ranking.values())

    def gains(c):
        return {k: float(v) for k, v in compare(errors(c, x, fixed)).items()}

    sensitivity = {
        "fresh": gains(scatter(sheets[0])),
        "frozen": gains(scatter(sheets[1])),
        "raw_training": gains(scatter(*sheets, adjust=False)),
    }
    omitted = [
        compare({k: np.delete(v, i, axis=0) for k, v in e.items()})
        for i in range(len(x))
    ]
    minimum = {k: float(min(y[k] for y in omitted)) for k in omitted[0]}
    clean = lambda k: intervals[0][k][1] > 0 and intervals[1][k][0] > 0
    return {
        "healthy": list(map(len, sheets)),
        "n": len(x),
        "draws": n,
        "parameters": link(c)[1].tolist(),
        "weights": rules(c)["linked"].tolist(),
        "methods": {
            k: {
                "difference_rmse": float(np.sqrt(loss(z))),
                "raw_rmse": float(np.sqrt(loss(z, True))),
                "by_mask": np.sqrt(2 * z.var(axis=0, ddof=1)).tolist(),
                "bias": z.mean(0).tolist(),
                "raw_by_mask": np.sqrt((z * z).mean(0)).tolist(),
            }
            for k, z in e.items()
        },
        "difference_gain": intervals[0],
        "raw_gain": intervals[1],
        "assignment_mse": ranking,
        "rank": int(rank),
        "sensitivity": sensitivity,
        "worst_omission": minimum,
        "passed": bool(
            rank == 1
            and all(
                clean(k) for k in comparisons[0] if k not in ("nk_over_mb", "predict_g")
            )
            and min(sensitivity[s]["reliability"] for s in ("fresh", "frozen")) > 0
        ),
        "location": bool(clean("nk_over_mb") and clean("mb_bg")),
    }


def run(folder, download=False):
    return report(*load(folder, download))


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
