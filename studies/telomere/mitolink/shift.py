"""Can calibrating to the target lab's early growth distribution rescue transfer?"""

import json
import sys
from dataclasses import replace
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import envelope, rate, sources
from .evaluate import HERE, comparison, gain, scores

PLAN = "a5f4e34fe5783a19b46d07a383b4d62fb754f6c71a58d803ce4e78fa1f0d37dd"


def scale(d):
    # One start per series suffices, even for an irregular observation schedule.
    z = d.subset(d.first)
    return np.exp(z.w @ np.log(z.x[:, 1]))


def rescale(d, v):
    x = d.x.copy()
    x[:, 1] /= v
    x[:, 8] /= v
    return replace(d, x=x)


def predict(a, b, local=False):
    if a is None:
        p = {}
        for tr, mask in b.split():
            for key, y in predict(tr, b.subset(mask), local=True).items():
                p.setdefault(key, np.zeros(len(b.y)))[mask] = y
        return p
    raw = rate.predict(a, b)
    source = scale(a)
    target = source if local else scale(b)
    c = m.RateClock.fit(a.x[:, 0], a.x[:, 1] / source, a.y, a.w)
    while_out = np.full(len(b.y), target)
    if not local and b.n > 1:
        for tr, mask in b.split():
            while_out[mask] = scale(tr)
    p = {
        "days": raw["days"],
        "growth": raw["growth"],
        "ridge": raw["ridge"],
        "ridge_count": raw["ridge_count"],
        "count": raw["count"],
        "zero": raw["zero"],
        "batch": c.forecast(b.x[:, 0], b.x[:, 1] / target),
        "excluding": c.forecast(b.x[:, 0], b.x[:, 1] / while_out),
        "other": c.forecast(b.x[:, 0], np.nan_to_num(b.extra[:, 0]) / target),
    }
    for k, cols in [
        ("no_growth", (0, 3, 4, 5, 6, 7)),
        ("scaled_ridge", (0, 3, 4, 5, 6, 7, 1, 8)),
    ]:
        pen = m.tune(a, cols)
        p[k] = m.grid(rescale(a, source), rescale(b, target), cols, False)[:, pen]
    return p


def examine(a, b):
    p = predict(a, b)
    alternate = p.pop("other")
    err, stat = scores(b, p)
    keep = np.isfinite(b.extra[:, 0])
    alt = scores(b.subset(keep), {"own": p["batch"][keep], "other": alternate[keep]})[0]

    def drops(q, z):
        pred = predict(q, z)
        return scores(z, pred)[1]

    o = [drops(tr, b) for tr, _ in a.split()] + [drops(a, tr) for tr, _ in b.split()]
    checks = {}
    for k in err:
        if k in ("batch", "excluding"):
            continue
        c = checks[k] = comparison(err[k], err["batch"])
        c["min_omission"] = min(gain(v[k]["mse"], v["batch"]["mse"]) for v in o)
    spec = comparison(alt["other"], alt["own"])
    return {
        "local": scores(b, {k: y for k, y in predict(None, b).items() if k != "other"})[
            1
        ],
        "source_speed": scale(a),
        "target_speed": scale(b),
        "checks": checks,
        "scores": stat,
        "specificity": spec,
        "passes": bool(
            spec["gain"] > 0
            and all(
                min(t["interval"][0], t["min_omission"]) > 0
                and stat["batch"]["mae"] < stat[k]["mae"]
                for k, t in checks.items()
            )
        ),
    }


def controls(a, b):
    t = envelope.bound(a, b)
    r = [envelope.bound(tr, b) for tr, _ in a.split()]
    q = [envelope.bound(a, tr) for tr, _ in b.split()]

    def summarize(v):
        return {
            "trials": len(v),
            "increasing": sum(i["increasing"] for i in v),
            "has_decrease": sum(i["negative"] > 0 for i in v),
            "unresolved": sum(i["unresolved"] > 0 for i in v),
        }

    return {"full": t, "omit_source": summarize(r), "omit_test": summarize(q)}


def build(folder):
    if sha256((HERE / "SHIFT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Shift plan mismatch")
    root = sources.cache(folder)
    out = {"plan": PLAN}
    for label, mode, std in (
        ("early", "early", False),
        ("supplied", "oracle", False),
        ("average", "average", False),
        ("controls", "early", True),
    ):
        a = rate.fixed(sources.sturm(root, std), mode)
        b = rate.fixed(sources.salpea(root, only_controls=std)[0], mode)
        out[label] = {}
        for key, x, y in (("salpea", a, b), ("sturm", b, a)):
            if label == "early":
                out[label][key] = {"bound": controls(x, y), "batch": examine(x, y)}
            else:
                out[label][key] = envelope.bound(x, y)
    out["passes"] = all(z["batch"]["passes"] for z in out["early"].values())
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
