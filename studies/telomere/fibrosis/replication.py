"""Can the blood measurement beat or supplement a separate disease study?"""

import json

import numpy as np

from biotwinbench.simulators.telomere_fibrosis import conditional_shuffle, replication

from . import selection
from .evaluate import clean
from .sources import ROOT, alt, candidates, checked

FIXED = [("fixed", "zero"), ("fixed", "copy"), ("fixed", "regional")]
REFIT = [
    ("joint", "lung"),
    ("joint_stratified", "stratified"),
    ("joint_ridge", "ridge"),
]


def pair(us):
    blood, rows = candidates()
    anchors = [
        (r[1], r[2])
        for r in rows
        if r[3] in ("rs2293607", "rs7705526", "rs1265164", "rs182059586", "rs35640778")
    ]
    if us:
        rows = selection.panel()
    files = ("usa_clinical", "usa_ehr") if us else ("susceptibility", "ehr")
    a, b = [
        json.loads((ROOT / (name + ".json")).read_text())["aligned"] for name in files
    ]
    data = []
    for r in rows:
        c, pos, key = r[1:4]
        val = r[10] if us else alt(r, blood["us"]["EUR"])
        if val is None or key not in a or key not in b:
            continue
        region = any(ch == c and abs(pos - loc) <= 1000000 for ch, loc in anchors)
        pal = set(r[4:6]) in (set("AT"), set("CG"))
        sign = 1 if r[8] <= 0.5 else -1
        data.append(
            (
                -sign * val,
                sign * a[key][0],
                a[key][1],
                sign * b[key][0],
                b[key][1],
                c,
                region,
                min(r[8], 1 - r[8]),
                key,
                pal,
            )
        )
    return [np.array(v) for v in zip(*data, strict=True)]


def run(data, detail=True):
    x, s, t, y, se, c, k, _f, ids, pal = data
    pred = replication(*data[:8])
    losses = {name: ((a - y) / se) ** 2 for name, a in pred.items()}
    rng = np.random.default_rng(26122301)
    groups = np.unique(c)
    out = {
        "n": len(x),
        "chromosomes": len(groups),
        "agreement": int((x * y > 0).sum()),
        "mse": {name: v.mean() for name, v in losses.items()},
        "gain": {},
    }
    draws = rng.integers(len(groups), size=(10000, len(groups))) if detail else None
    for a, b in FIXED + REFIT:
        u, v = [np.array([losses[m][c == g].sum() for g in groups]) for m in [a, b]]
        out["gain"][b] = 100 * (1 - u.sum() / v.sum())
        if detail:
            out.setdefault("paired", {})[b] = np.quantile(
                100 * (1 - u[draws].sum(axis=1) / v[draws].sum(axis=1)), [0.025, 0.975]
            ).tolist()
            out.setdefault("lowest_delete", {})[b] = np.min(
                100 * (1 - (u.sum() - u) / (v.sum() - v))
            )
    if detail:
        p, check = conditional_shuffle(x, s, y, se, c, rng)
        if not np.isclose(check, losses["joint"].sum(), rtol=1e-10):
            raise ValueError("Randomization disagreement")
        out["shuffle_p"] = p
        out["blood_slope_source"] = np.sum(x * s / t**2) / np.sum((x / t) ** 2)
        out["blood_slope_target"] = np.sum(x * y / se**2) / np.sum((x / se) ** 2)
        out["ablate"] = {
            name: run([v[mask] for v in data], False)
            for name, mask in [("known", ~k), ("chr11", c != 11), ("palindromes", ~pal)]
        }
        out["contribution"] = {
            name: {key: diff for key, diff in zip(ids, losses[name] - losses[model])}
            for model, name in REFIT
        }
    return out


def decision(a, b, pairs):
    def all_positive(values, threshold):
        return all(values[n] > threshold for _, n in pairs)

    res = {
        "n": a["n"] >= 60 and a["chromosomes"] >= 15,
        "gain": all(a["gain"][n] >= 5 for _, n in pairs),
        "paired": all(a["paired"][n][0] > 0 for _, n in pairs),
        "delete": all_positive(a["lowest_delete"], 0),
        "outside_known": all(
            a["ablate"]["known"]["gain"][n] > 0 for _, n in pairs if n != "regional"
        ),
    }
    if pairs == FIXED:
        res["direction"] = a["agreement"] >= 0.6 * a["n"]
    else:
        res.update(
            reverse=all_positive(b["gain"], 0),
            shuffle=max(a["shuffle_p"], b["shuffle_p"]) < 0.05,
        )
    res["passed"] = all(res.values())
    return res


def study(us=False):
    checked(
        ROOT / "REPLICATION.md",
        "0460b1cdfc159d38c4797c2e581a58619fde8b4d1066138eedc6d034353624c4",
    )
    d = pair(us)
    a = run(d)
    b = run([d[i] for i in [0, 3, 4, 1, 2, 5, 6, 7, 8, 9]])
    return clean(
        {
            "ehr": a,
            "clinical": b,
            "fixed": decision(a, b, FIXED),
            "refit": decision(a, b, REFIT),
        }
    )
