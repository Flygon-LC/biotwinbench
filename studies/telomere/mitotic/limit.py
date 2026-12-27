"""Account for every linear conversion of the original and revised growth predictions."""

import json
import sys
from fractions import Fraction as Q
from hashlib import sha256

from .bound import rational_weights
from .evaluate import HERE, m, sources
from .relay import folds

PLAN = "2b47ff7ce44dfbad7f92b0ac122b3ec8373a068fef6fe0a57617246c3ede38e0"
CONTROLS = ("direct_linear", "five_linear", "matched", "days", "speed_time", "zero")


def values(x):
    return [Q(float(a)) for a in x]


def inner(a, b, w):
    return sum(r * t * u for r, t, u in zip(a, b, w, strict=True))


def floor(y, xs, w, affine):
    """Weighted orthogonal projection with exact arithmetic. Ignore dependent columns."""
    if not affine and len(xs) != 1:
        raise ValueError("Proportional fit needs one column")
    basis = []
    residual = y
    for column in ([[Q(1)] * len(y)] if affine else []) + xs:
        for b, d in basis:
            scale = inner(column, b, w) / d
            column = [c - scale * u for c, u in zip(column, b, strict=True)]
        den = inner(column, column, w)
        if not den:
            continue
        basis.append((column, den))
        k = inner(residual, column, w) / den
        if not affine:
            k = min(k, Q(0))
        residual = [r - k * u for r, u in zip(residual, column, strict=True)]
    return inner(residual, residual, w)


def fit(d):
    p = folds(d)
    y = values(d.actual[:, 1])
    w = rational_weights(d)
    controls = {}
    for k in CONTROLS:
        e = [a - b for a, b in zip(y, values(p[k]), strict=True)]
        controls[k] = inner(e, e, w)
    x = {
        "growth": values(p["growth"]),
        "curve": values(p["curve"]),
        "observed": values(d.actual[:, 0]),
    }
    bounds = {
        name + suffix: floor(y, [col], w, affine)
        for name, col in x.items()
        for suffix, affine in [("", False), ("_affine", True)]
    }
    bounds["both_affine"] = floor(y, [x["growth"], x["curve"]], w, True)
    return controls, bounds


def profile(d):
    controls, bounds = fit(d)
    drops = [fit(tr) for tr, _ in d.split()]
    return {
        "lines": d.n,
        "controls": {k: float(v) for k, v in controls.items()},
        "models": {
            name: {
                "floor": float(f),
                "above": [k for k, v in controls.items() if f > v],
                "above_on_omission": {
                    k: sum(b[name] > c[k] for c, b in drops) for k in controls
                },
            }
            for name, f in bounds.items()
        },
    }


def build(folder):
    if sha256((HERE / "LIMIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    root = sources.cache(folder)
    (src, dst, original, _), _ = sources.joined(root)
    return {
        "plan": PLAN,
        "forward": profile(m.History.make(dst)),
        "reverse": profile(m.History.make(src)),
        "reverse_original": profile(m.History.make(original)),
        "sturm_ts": profile(m.History.make(src, 3)),
        "sturm_ts_original": profile(m.History.make(original, 3)),
        "korea_ts": profile(m.History.make(sources.korean(root)[1])),
    }


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
