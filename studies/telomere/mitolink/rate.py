"""Can a growth-linked clock transport from one lab to the other?"""

import json
import sys
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import sources
from .evaluate import HERE, comparison, gain, scores
from .growth import fit

PLAN = "438ef639f79ca088345d7a94c7237b45b1b03ad53349badb2fa5ab82f1d35498"


def fixed(rows, mode="early"):
    if mode not in {"early", "oracle", "average"}:
        raise ValueError("Unknown schedule")
    donors = []
    series = []
    design = []
    targets = []
    other = []
    first = []
    for i, (k, r) in enumerate(rows):
        if len(r) < 3:
            continue
        dt, dg, dy, _ = r[1] - r[0]
        if dt <= 0 or np.any(np.diff(r[:, 0]) <= 0):
            raise ValueError("Unordered readings")
        available = [
            max(0, (a[1, 1] - a[0, 1]) / (a[1, 0] - a[0, 0]))
            for l, (key, a) in enumerate(rows)
            if key == k and l != i and len(a) > 1 and a[1, 0] <= r[1, 0]
        ]
        for j in range(2, len(r)):
            h, g, y, _ = r[j] - r[1]
            speed = max(0, g / h if mode == "oracle" else dg / dt)
            t = h + (dt / 2 if mode == "average" else 0)
            design.append(
                [
                    t,
                    speed,
                    j - 1,
                    np.log(t),
                    dt,
                    h + dt,
                    dy,
                    dy * min(3, h / dt),
                    t * speed,
                ]
            )
            targets.append(y + (dy / 2 if mode == "average" else 0))
            donors.append(k)
            series.append(i)
            first.append(j == 2)
            other.append([np.mean(available) if available else np.nan])
    ids = np.unique(donors, return_inverse=True)[1]
    return m.Windows(
        ids,
        np.array(series),
        np.array(design),
        np.array(targets),
        np.array(other),
        np.array(first),
        m.weights(ids, series),
    )


def predict(a, b, full=False):
    if a is None:
        pred = {}
        for tr, mask in b.split():
            for k, v in predict(tr, b.subset(mask), full).items():
                pred.setdefault(k, np.zeros(len(b.y)))[mask] = v
        return pred
    time, v, n = a.x[:, :3].T
    t, s, count = b.x[:, :3].T
    p = {"zero": np.zeros(len(t))}
    for power, key in [(0, "days"), (0.5, "mix"), (1, "growth")]:
        c = m.RateClock.fit(time, v, a.y, a.w, power)
        p[key] = c.forecast(t, s)
        if key == "mix":
            p["other"] = c.forecast(t, np.nan_to_num(b.extra[:, 0]))
    p["count"] = count * ((a.w * n) @ a.y) / ((a.w * n) @ n)
    p["mean"] = (p["growth"] + p["days"]) / 2
    sw = np.sqrt(a.w)
    cf = np.linalg.lstsq(sw[:, None] * np.c_[time, time * v], sw * a.y, rcond=None)[0]
    p["additive"] = t * cf[0] + t * s * cf[1]
    p["ridge_count"] = fit(a, b, True)[0]
    cols = (0, 3, 4, 5, 6, 7, 1, 8)
    p["ridge"] = m.grid(a, b, cols, False)[:, m.tune(a, cols)]
    if full:
        for i in range(21):
            c = m.RateClock.fit(time, v, a.y, a.w, i / 20)
            p[str(i)] = c.forecast(t, s)
    return p


def report(a, b, full=True):
    p = predict(a, b, full)
    profile = {str(i): p.pop(str(i)) for i in range(21)} if full else {}
    alt = p.pop("other")
    sq, stats = scores(b, p)
    c = {k: comparison(t, sq["mix"]) for k, t in sq.items() if k != "mix"}
    out = {"scores": stats, "checks": c}
    if not full:
        return out
    last = np.r_[b.series[1:] != b.series[:-1], True]
    out["profile"] = [v["mse"] for v in scores(b, profile)[1].values()]
    for tag, mask in [("first", b.first), ("last", last)]:
        out[tag] = scores(b.subset(mask), {k: v[mask] for k, v in p.items()})[1]
    o = [scores(tr, predict(a, tr))[1] for tr, _ in b.split()]
    if a is not None:
        o.extend(scores(b, predict(tr, b))[1] for tr, _ in a.split())
    for key, val in c.items():
        val["min_omission"] = min(gain(t[key]["mse"], t["mix"]["mse"]) for t in o)
    keep = np.isfinite(b.extra[:, 0])
    z = b.subset(keep)
    errs, stats2 = scores(z, {"mix": p["mix"][keep], "other": alt[keep]})
    out["specificity"] = {
        "donors": z.n,
        "forecasts": len(z.y),
        "scores": stats2,
        "check": comparison(errs["other"], errs["mix"]),
    }
    out["passes"] = bool(
        all(c[k]["interval"][0] > 0 for k in ("days", "growth"))
        and all(
            v["gain"] > 0
            and v["min_omission"] > 0
            and stats["mix"]["mae"] < stats[k]["mae"]
            for k, v in c.items()
        )
        and out["specificity"]["check"]["gain"] > 0
    )
    return out


def build(folder):
    if sha256((HERE / "RATE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Rate plan mismatch")
    root = sources.cache(folder)
    out = {"plan": PLAN}
    for label, mode, standard, strict in [
        ("forecast", "early", False, False),
        ("supplied_growth", "oracle", False, False),
        ("midpoint", "average", False, False),
        ("controls", "early", True, False),
        ("unique", "early", False, True),
    ]:
        a = fixed(sources.sturm(root, standard), mode)
        b = fixed(sources.salpea(root, strict, standard)[0], mode)
        out[label] = {}
        for k, x, y in (("salpea", a, b), ("sturm", b, a)):
            out[label][k] = {
                "forecasts": len(y.y),
                "donors": y.n,
                "transfer": report(x, y, label == "forecast"),
                "local": report(None, y, label == "forecast"),
            }
    out["passes"] = all(
        v["transfer"]["passes"]
        and all(v["local"]["checks"][k]["gain"] > 0 for k in ("days", "growth"))
        for v in out["forecast"].values()
    )
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
