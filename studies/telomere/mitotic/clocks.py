"""Compare passage and growth with the rates fit independently for every lab."""

import json
import sys
from hashlib import sha256

import numpy as np

from . import figure
from .evaluate import HERE, gain, m, panel, sources

PLAN = "91f53e519da5028d572038c88789f6200e3753b64599082b02c939605bc101ed"


def data(rows, mode, first):
    start = int(mode != "observed")
    selected = []
    for key, r in rows:
        series = r[start:]
        if first:
            series = series[:2]
        if len(series) < 2:
            continue
        if np.any(np.diff(r[:, 0]) <= 0) or min(r[:, 2]) <= 0:
            raise ValueError("Check passages")
        h, d, y = (series[1:] - series[0]).T
        y = np.log(series[1:, 2]) - np.log(series[0, 2])
        if start:
            x = h * (r[1, 1] - r[0, 1]) / (r[1, 0] - r[0, 0])
            reserve = max(5, 60 - r[1, 1])
            g = x if mode == "linear" else -reserve * np.expm1(-x / reserve)
        else:
            g = d
        selected.append((key, np.c_[h, g], np.c_[d, y]))
    keys, design, actual = zip(*selected, strict=True)
    _, ix, n = np.unique(keys, return_inverse=True, return_counts=True)
    lens = [len(a) for a in actual]
    w = np.repeat(1 / (len(n) * n[ix] * lens), lens)
    return m.History(
        np.repeat(ix, lens),
        w,
        np.concatenate(design),
        np.concatenate(actual),
        np.zeros(len(w)),
        np.concatenate([np.arange(k) == 0 for k in lens]),
        len(keys),
    )


def predictions(d, source=None):
    p = {
        name: np.zeros(len(d.groups)) for name in ("zero", "passage", "growth", "both")
    }
    for tr, va in d.split() if source is None else [(source, d)]:
        mask = np.isin(d.groups, va.groups)
        for name, cols in [("passage", (0,)), ("growth", (1,)), ("both", (0, 1))]:
            p[name][mask] = m.passage_prediction(tr, va, cols)
    return p


def test(d, src=None):
    sq, scores = panel(d, 1, predictions(d, src))
    stats = {
        "lines": d.n,
        "series": d.nseries,
        "targets": len(d.groups),
        "scores": scores,
    }
    draws = np.random.default_rng(6505).integers(d.n, size=(5000, d.n))
    drops = [panel(tr, 1, predictions(tr, src))[1] for tr, _ in d.split()]
    if src is not None:
        drops.extend(panel(d, 1, predictions(d, tr))[1] for tr, _ in src.split())
    a = sq["passage"]
    for k in ("growth", "both"):
        v = sq[k]
        sens = min(gain(s["passage"]["mse"], s[k]["mse"]) for s in drops)
        ci = np.percentile(
            gain(a[draws].mean(1), v[draws].mean(1)), [2.5, 97.5]
        ).tolist()
        stats[k] = {
            "gain": gain(a.mean(), v.mean()),
            "interval": ci,
            "won": int((v < a).sum()),
            "min_omit": sens,
            "passes": bool(
                min(sens, ci[0]) > 0
                and scores[k]["mae"] < scores["passage"]["mae"]
                and v.mean() < a.mean()
            ),
        }
    return stats


def build(folder):
    if sha256((HERE / "CLOCKS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    root = sources.cache(folder)
    a, b, _ = sources.h.read(root)
    rows = {
        "sturm": [
            (s["line"], np.array(s["points"])[:, 1:4])
            for s in a
            if not s["tert"] and s["treatment"] in ("Control_3", "Control_21")
        ],
        "lee": [(i, np.array(r["points"])[:, 1:4]) for i, r in enumerate(b)],
        "oja": figure.traces(root),
    }
    # Post-review sensitivity. The main protocol includes both oxygen groups.
    standard = [
        (s["line"], np.array(s["points"])[:, 1:4])
        for s in a
        if not s["tert"] and s["treatment"] == "Control_21"
    ]
    out = {"plan": PLAN}
    for mode in ("observed", "linear", "saturating"):
        for first in (False, True):
            groups = {k: data(v, mode, first) for k, v in rows.items()}
            local = {k: test(d) for k, d in groups.items()}
            transfers = {
                k + "_to_" + t: test(d, s)
                for k, s in groups.items()
                for t, d in groups.items()
                if k != t
            }
            out[mode + ("_first" if first else "")] = {
                "local": local,
                "posthoc_control_21": test(data(standard, mode, first)),
                "transfer": transfers,
                "consistent": {
                    j: all(v[j]["passes"] for v in local.values())
                    for j in ("growth", "both")
                },
            }
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
