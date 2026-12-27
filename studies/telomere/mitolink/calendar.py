"""Audit donor-history substitutions and batch availability in calendar order."""

import json
import sys
from dataclasses import replace
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import batch, rate, shift, sources
from .evaluate import HERE, comparison, scores

PLAN = "277e955fef3983b127f868532af37cea17c8115ad7d3eda54a315a63f0f7cf9a"


def fixed_alt(rows, times):
    b = rate.fixed(rows)
    subset = []
    for i in b.series:
        k, r = rows[i]
        options = [
            (a[1, 1] - a[0, 1]) / (a[1, 0] - a[0, 0])
            for j, (g, a) in enumerate(rows)
            if k == g
            and j != i
            and len(a) > 1
            and a[1, 0] <= r[1, 0]
            and times[j][1] <= times[i][1]
        ]
        subset.append([np.mean(options) if options else np.nan])
    return replace(b, extra=np.array(subset))


def rolling_alt(rows, times, reverse):
    dest = []
    for i, (key, a) in enumerate(rows):
        for j in range(1, len(a) - 1):
            candidates = []
            for k, (label, b) in enumerate(rows):
                if key != label or k == i:
                    continue
                for p in range(1, len(b)):
                    if b[p, 0] > a[j, 0] or times[k][p] > times[i][j]:
                        continue
                    dt = b[p, 0] - b[p - 1, 0]
                    h = a[j + 1, 0] - a[j, 0]
                    dg = b[p, 1] - b[p - 1, 1]
                    x = b[:, 2 if reverse else 3]
                    ds = x[p] - x[p - 1]
                    candidates.append(
                        (
                            b[p, 0],
                            [
                                ds,
                                x[p] - x[0],
                                ds * min(3, h / dt),
                                dg,
                                dg / dt,
                                dg * h / dt,
                                b[p, 1] - b[0, 1],
                            ],
                        )
                    )
            last = max((q[0] for q in candidates), default=None)
            dest.append(
                np.mean([v for age, v in candidates if age == last], axis=0)
                if candidates
                else np.full(7, np.nan)
            )
    return np.asarray(dest)


def mismatch(b, p, q):
    keep = np.isfinite(b.extra[:, 0])
    z = b.subset(keep)
    sq, stats = scores(z, {"own": p[keep], "swap": q[keep]})
    return {
        "donors": z.n,
        "forecasts": len(z.y),
        "scores": stats,
        "check": comparison(sq["swap"], sq["own"]),
    }


def early_only(a, b, times):
    origin = np.asarray([times[j][1] for j in b.series])
    s = shift.scale(a)
    vals = []
    fallbacks = 0
    for key, t in zip(b.donor, origin, strict=True):
        available = (origin <= t) & (key != b.donor)
        if not available.any():
            fallbacks += 1
            vals.append(s)
        else:
            vals.append(shift.scale(b.subset(available)))
    cols = batch.FULL
    p = batch.forecasts(a, b)
    p.pop("other")
    p["early"] = m.grid(
        shift.rescale(a, s), shift.rescale(b, np.array(vals)), cols, False
    )[:, m.tune(a, cols)]
    sq, stat = scores(b, p)
    return {
        "fallback": fallbacks,
        "forecasts": len(b.y),
        "scores": stat,
        "vs_history": comparison(sq["history"], sq["early"]),
        "vs_unscaled": comparison(sq["unscaled"], sq["early"]),
    }


def build(folder):
    if sha256((HERE / "CALENDAR.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Calendar plan mismatch")
    root = sources.cache(folder)
    left = sources.salpea(root)[0]
    right = sources.sturm(root)
    times = sources.sturm(root, stamps=True)
    if any(np.any(r[1:] < r[:-1]) for r in times):
        raise ValueError("Unexpected calendar order")
    a = rate.fixed(left)
    b = fixed_alt(right, times)
    out = {
        "plan": PLAN,
        "sturm": early_only(a, b, times),
        "salpea": early_only(b, a, [row[:, 0] for _, row in left]),
    }
    for label, f, model in [
        ("transfer", rate.predict, "mix"),
        ("local", lambda _, b: rate.predict(None, b), "mix"),
        ("batch", shift.predict, "batch"),
        ("scaled", batch.forecasts, "scaled"),
    ]:
        p = f(a, b)
        out[label] = mismatch(b, p[model], p["other"])
    for reverse, tag in [(False, "telomere"), (True, "mitochondrial")]:
        x = m.Windows.make(left, reverse)
        y = m.Windows.make(right, reverse)
        alt = rolling_alt(right, times, reverse)
        y = replace(y, extra=alt)
        for model, cols, data in [
            ("linked", slice(13, 16), alt[:, :3]),
            ("growth", slice(9, 13), alt[:, 3:]),
        ]:
            design = y.x.copy()
            design[:, cols] = np.nan_to_num(data)
            j = m.tune(x, model)
            out[tag + "_" + model] = mismatch(
                y,
                m.grid(x, y, model, False)[:, j],
                m.grid(x, replace(y, x=design), model, False)[:, j],
            )
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
