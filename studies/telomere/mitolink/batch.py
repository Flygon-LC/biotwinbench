"""Check early-speed normalization with flexible history controls and two further studies."""

import json
import sys
from dataclasses import replace
from hashlib import sha256
from xml.etree import ElementTree

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import rate, shift, sources
from .evaluate import HERE, comparison, gain, scores

PLAN = "22dda9c3f919b58956d12172412c742daa4775285fd6b20e0688d9d66721b02e"
BASE = (0, 3, 4, 5, 6, 7)
FULL = (*BASE, 1, 8)


def bonab(root):
    path = root / "bonab.xml"
    if sha256(path.read_bytes()).hexdigest() != sources.FILES[path.name][1]:
        raise ValueError("Unverified aggregate table")
    tbl = ElementTree.parse(path).find(".//table-wrap")
    days = 0
    total = 0
    z = []
    for row in list(tbl.iter("tr"))[1:]:
        cells = list(row)
        days += float(cells[2].text.split()[0])
        total += float(cells[3].text.split()[0])
        if cells[4].text != "-":
            z.append([days, total, np.log(float(cells[4].text.split()[0])), np.nan])
    if len(z) != 5:
        raise ValueError("Unexpected number of aggregate averages")
    return [(0, np.array(z))]


def forecasts(a, b, local=False):
    v = shift.scale(a)
    z = v if local else shift.scale(b)
    p = {
        "zero": np.zeros(len(b.y)),
        "average": -0.5 * b.x[:, 6],
        "days": m.RateClock.fit(a.x[:, 0], a.x[:, 1], a.y, a.w, 0).forecast(
            b.x[:, 0], b.x[:, 1]
        ),
    }
    for k, cols, quad in [
        ("history", BASE, False),
        ("history_quad", BASE, True),
        ("history_count", (*BASE, 2), False),
        ("scaled", FULL, False),
        ("scaled_quad", FULL, True),
    ]:
        j = m.tune(a, cols, quad)
        tr = shift.rescale(a, v)

        def run(d, scale, train=tr, choice=cols, nonlinear=quad, index=j):
            return m.grid(train, shift.rescale(d, scale), choice, nonlinear)[:, index]

        p[k] = run(b, z)
        if k == "scaled":
            p["unscaled"] = run(b, v)
            if not local and b.n > 1:
                out = np.zeros(len(b.y))
                for u, mask in b.split():
                    out[mask] = shift.scale(u)
                p["excluding"] = run(b, out)
            x = b.x.copy()
            x[:, 1] = np.nan_to_num(b.extra[:, 0])
            x[:, 8] = x[:, 0] * x[:, 1]
            p["other"] = run(replace(b, x=x), z)
    return p


def predict(train, b):
    if train:
        all_models = [forecasts(a, b) for a in train]
        return {k: np.mean([d[k] for d in all_models], axis=0) for k in all_models[0]}
    p = {}
    for tr, mask in b.split():
        for key, y in forecasts(tr, b.subset(mask), True).items():
            p.setdefault(key, np.zeros(len(b.y)))[mask] = y
    return p


def report(train, b):
    pred = predict(train, b)
    other = pred.pop("other")
    err, stat = scores(b, pred)
    r = {"scores": stat}
    for tag, mask in (
        ("first", b.first),
        ("last", np.r_[b.series[1:] != b.series[:-1], True]),
    ):
        r[tag] = scores(b.subset(mask), {k: y[mask] for k, y in pred.items()})[1]
    if b.n == 1:
        return r
    c = r["checks"] = {
        k: comparison(v, err["scaled"]) for k, v in err.items() if k != "scaled"
    }
    keep = np.isfinite(b.extra[:, 0])
    if keep.any():
        sb = b.subset(keep)
        e, _ = scores(sb, {"other": other[keep], "own": pred["scaled"][keep]})
        r["specificity"] = {
            "donors": sb.n,
            "forecasts": len(sb.y),
            "check": comparison(e["other"], e["own"]),
        }

    def drop(folds, test):
        _, d = scores(test, predict(folds, test))
        return gain(d["history"]["mse"], d["scaled"]["mse"])

    omission = [drop(train, z) for z, _ in b.split()]
    for i, t in enumerate(train):
        omission.extend(
            drop([*train[:i], tr, *train[i + 1 :]], b) for tr, _ in t.split()
        )
    r["min_omission"] = min(omission)
    r["passes"] = bool(
        min(omission) > 0
        and ("specificity" not in r or r["specificity"]["check"]["gain"] > 0)
        and all(
            c[k]["interval"][0] > 0 and stat[k]["mae"] > stat["scaled"]["mae"]
            for k in ("history", "history_quad", "days", "zero")
        )
    )
    return r


def build(folder):
    from . import oja

    if sha256((HERE / "BATCH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Batch plan mismatch")
    root = sources.cache(folder)
    out = {"plan": PLAN, "alignment": oja.checks(root)}
    a = rate.fixed(sources.sturm(root))
    b = rate.fixed(sources.salpea(root)[0])
    c = rate.fixed(oja.traces(root))
    d = rate.fixed(bonab(root))
    for lab, y, tcases in (
        ("sturm", a, {"salpea": [b]}),
        ("salpea", b, {"sturm": [a]}),
        ("oja", c, {"sturm": [a], "salpea": [b], "ensemble": [a, b]}),
        ("bonab", d, {"sturm": [a], "salpea": [b], "ensemble": [a, b]}),
    ):
        out[lab] = {
            "units": y.n,
            "forecasts": len(y.y),
            "transfer": {k: report(ls, y) for k, ls in tcases.items()},
        }
        if y.n > 1:
            out[lab]["local"] = report([], y)
    out["passes"] = all(
        out[lab]["transfer"][src]["passes"]
        and out[lab]["local"]["checks"]["history"]["gain"] > 0
        for lab, src in (("sturm", "salpea"), ("salpea", "sturm"), ("oja", "ensemble"))
    )
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
