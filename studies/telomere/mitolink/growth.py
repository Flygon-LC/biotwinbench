"""Does measured growth history add information above the observation schedule?"""

import json
import sys
from dataclasses import replace
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import sources
from .evaluate import HERE, comparison, gain, scores

PLAN = "b164a2c742150508e70fa1f209bbf07a9c223a7f67d81788eb871fd67f3a97ab"


def matrix(rows, reverse, serial, levels):
    d = m.Windows.make(rows, reverse)
    extra = []
    alt = []
    for i, (donor, a) in enumerate(rows):
        target = 3 if reverse else 2
        for j in range(1, len(a) - 1):
            t = a[j, 0]
            h = a[j + 1, 0] - t
            feat = [j, np.log(j)]
            if levels:
                feat.append(a[0, target])
                if serial:
                    feat.append(a[j, target])
            extra.append(feat)
            candidates = []
            for k, (other, b) in enumerate(rows):
                if i == k or donor != other:
                    continue
                p = np.searchsorted(b[:, 0], t, side="right") - 1
                if p < 1:
                    continue
                dt, dg = b[p, :2] - b[p - 1, :2]
                candidates.append(
                    (b[p, 0], [dg, dg / dt, dg * h / dt, b[p, 1] - b[0, 1]])
                )
            if candidates:
                latest = max(q[0] for q in candidates)
                alt.append(
                    np.mean([v for time, v in candidates if time == latest], axis=0)
                )
            else:
                alt.append([np.nan] * 4)
    x = np.c_[d.x[:, : 9 if serial else 6], np.array(extra), d.x[:, 9:13]]
    return replace(d, x=x, y=d.y if serial else d.y + d.x[:, 7], extra=np.array(alt))


def swap(d):
    if not np.isfinite(d.extra).all():
        raise ValueError("Missing matched series")
    return replace(d, x=np.c_[d.x[:, :-4], d.extra])


def fit(a, b, linked, quad=False, also=False):
    cols = range(b.x.shape[1] - (0 if linked else 4))
    if a is not None:
        pen = m.tune(a, cols, quad)
        y = m.grid(a, b, cols, quad)[:, pen]
        alt = np.zeros(len(b.y))
        if also:
            mask = np.isfinite(b.extra[:, 0])
            if mask.any():
                alt[mask] = m.grid(a, swap(b.subset(mask)), cols, quad)[:, pen]
        return y, alt
    y, alt = np.zeros(len(b.y)), np.zeros(len(b.y))
    for aa, mask in b.split():
        y[mask], alt[mask] = fit(aa, b.subset(mask), linked, quad, also)
    return y, alt


def omission(a, b):
    ref = fit(a, b, False)[0]
    link = fit(a, b, True)[0]
    return gain(b.w @ ((ref - b.y) ** 2), b.w @ ((link - b.y) ** 2))


def report(a, b):
    link, alt = fit(a, b, True, also=True)
    pred = {
        "zero": np.zeros(len(b.y)),
        "base": fit(a, b, False)[0],
        "growth": link,
        "quadratic": fit(a, b, False, True)[0],
        "growth_quadratic": fit(a, b, True, True)[0],
    }
    sq, stats = scores(b, pred)
    checks = {k: comparison(sq[k], sq["growth"]) for k in ("base", "zero", "quadratic")}
    q = checks["base"]
    q["first_gain"] = gain(
        *(
            b.subset(b.first).w @ ((pred[k][b.first] - b.y[b.first]) ** 2)
            for k in ("base", "growth")
        )
    )
    if a is None:
        lost = [omission(None, tr) for tr, _ in b.split()]
    else:
        lost = [omission(tr, b) for tr, _ in a.split()]
        lost.extend(
            gain(sq["base"].sum() - sq["base"], sq["growth"].sum() - sq["growth"])
        )
    q["min_omission"] = min(lost)
    keep = np.isfinite(b.extra[:, 0])
    z = b.subset(keep)
    train_alt = None if a is None else swap(a.subset(np.isfinite(a.extra[:, 0])))
    matched = {k: pred[k][keep] for k in ("base", "growth")}
    matched["other"] = alt[keep]
    matched["trained_other"] = fit(train_alt, swap(z), True)[0]
    train_real = None if a is None else a.subset(np.isfinite(a.extra[:, 0]))
    matched["trained_real"] = fit(train_real, z, True)[0]
    errs, sub = scores(z, matched)
    spec = {
        "forecasts": len(z.y),
        "donors": z.n,
        "scores": sub,
        "vs_base": comparison(errs["base"], errs["growth"]),
        "vs_other": comparison(errs["other"], errs["growth"]),
        "vs_trained_other": comparison(errs["trained_other"], errs["trained_real"]),
    }
    return {
        "scores": stats,
        "checks": checks,
        "specificity": spec,
        "passes": bool(
            q["interval"][0] > 0
            and q["min_omission"] > 0
            and stats["growth"]["mae"] < stats["base"]["mae"]
            and all(v["gain"] > 0 for v in checks.values())
            and all(
                spec[k]["gain"] > 0 for k in ("vs_base", "vs_other", "vs_trained_other")
            )
        ),
    }


def build(folder):
    if sha256((HERE / "GROWTH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Growth plan mismatch")
    root = sources.cache(folder)
    labs = {"salpea": sources.salpea(root)[0], "sturm": sources.sturm(root)}
    out = {"plan": PLAN}
    for rev, target in enumerate(("telomere", "mitochondrial")):
        for serial, tag in [(True, "serial"), (False, "baseline")]:
            d = out[target + "_" + tag] = {}
            for levels, kind in [(True, "local"), (False, "transfer")]:
                tables = {k: matrix(v, rev, serial, levels) for k, v in labs.items()}
                d[kind] = {
                    k: report(None if levels else tables[other], tables[k])
                    for k, other in (("salpea", "sturm"), ("sturm", "salpea"))
                }
            d["passes"] = all(
                v["passes"] for key in ("local", "transfer") for v in d[key].values()
            )
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
