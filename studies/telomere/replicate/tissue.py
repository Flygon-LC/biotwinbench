"""Can the earlier GTEx coefficient travel to non-tumor comparison tissue?"""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.stats import t

from biotwinbench.simulators.telomere_replicate import donor_readout, relative
from biotwinbench.simulators.telomere_terra import center, split, weights
from biotwinbench.simulators.tissue_telomeres import Calibration, pooled_correlation
from studies.telomere.tissues.sources import load

from .evaluate import gain, people, tidy

HERE = Path(__file__).parent


def get(folder):
    with closing(
        load_workbook(folder / "table1.xlsx", read_only=True, data_only=True)
    ) as w:
        rows = defaultdict(dict)
        for v in w["Unpaired Set"].iter_rows(min_row=2, values_only=True):
            if v[3] in rows[v[1]]:
                raise ValueError("duplicate sample")
            rows[v[1]][v[3]] = v
        alt = defaultdict(dict)
        for v in w["Replicate Samples"].iter_rows(min_row=2, values_only=True):
            if v[5] in ("LPS vs WXS", "WGS vs WXS"):
                alt[v[1], v[5]].setdefault(v[3], v)
    values = {}
    for who, u in rows.items():
        if not {"NB", "TP", "NT"} <= u.keys():
            continue
        b, s, n = (u[k] for k in ("NB", "TP", "NT"))
        if len({(a[0], a[4], a[5]) for a in (b, s, n)}) != 1:
            raise ValueError("different centers")
        if b[5] != "WXS":
            continue
        values[who] = (
            b[0],
            b[0] + "/" + b[4],
            b[9],
            float(b[10] == "female"),
            s[6],
            b[6],
            n[6],
        )
    counts = Counter(v[1] for v in values.values())
    main = {k: v for k, v in values.items() if counts[v[1]] >= 10}
    checks = {}
    for (who, method), u in sorted(alt.items()):
        if (
            who in main
            or who in checks
            or who not in rows
            or not {"NB", "TP", "NT"} <= u.keys()
            or "NB" not in rows[who]
        ):
            continue
        b, s, n = (u[k] for k in ("NB", "TP", "NT"))
        meta = rows[who]["NB"]
        if len({v[0] for v in [b, s, n, meta]}) != 1 or not meta[9]:
            continue
        checks[who] = (
            b[0],
            b[0] + "/" + method,
            meta[9],
            float(meta[10] == "female"),
            s[10],
            b[10],
            n[15],
            s[15],
            b[15],
            n[10],
        )
    small = Counter(v[1] for v in checks.values())
    return list(main.values()), [v for v in checks.values() if small[v[1]] >= 5]


def arrays(rows, reverse=False):
    groups = np.array([v[1] for v in rows])
    sites = np.array([v[0] for v in rows])
    z = np.asarray([v[2:] for v in rows], float)
    st = 5 if reverse else 2
    x = np.column_stack(
        [
            relative(z[:, 0], groups),
            center(z[:, 1], groups),
            relative(z[:, st], groups),
            relative(z[:, st + 1], groups),
        ]
    )
    y = relative(z[:, st + 2], groups)
    if not np.isfinite(x).all():
        raise ValueError("missing input")
    return groups, sites, x, y


def oof(g, s, x, y, rho):
    out = {}
    for i in split(s):
        keep = np.ones(len(s), bool)
        keep[i] = False
        p = donor_readout(x[keep], y[keep], g[keep], x[i], rho)
        for k, v in p.items():
            out.setdefault(k, np.empty(len(y)))[i] = v
    return out


PAIRS = {
    "added": ("tumor", "tumorPlus"),
    "age": ("age", "agePlus"),
    "linear": ("linear", "tumorPlus"),
    "rich": ("rich", "tumorPlus"),
    "fixed": ("fixed", "tumorPlus"),
    "direct": ("tumor", "linear"),
}


def scores(g, p, y):
    loss = {k: (v - y) ** 2 for k, v in p.items() if k != "loading"}
    w = weights(g)
    return {
        k: gain(w @ np.column_stack((loss[a], loss[b]))) for k, (a, b) in PAIRS.items()
    }


def run(folder, download):
    tr, _, _ = load(folder, download)
    rho = pooled_correlation(Calibration.fit(tr), tr)
    main, small = get(folder)
    g, s, x, y = arrays(main)
    p = oof(g, s, x, y, rho)
    result = scores(g, p, y)
    omitted = {}
    for site in np.unique(s):
        i = s != site
        pred = oof(g[i], s[i], x[i], y[i], rho)
        omitted[site] = scores(g[i], pred, y[i])
    rng = np.random.default_rng(229)
    df = len(omitted) - 1
    details = {}
    for k, (a, b) in PAIRS.items():
        e = np.column_stack([(p[a] - y) ** 2, (p[b] - y) ** 2])
        v = np.array([r[k] for r in omitted.values()])
        width = t.ppf(0.975, df) * np.sqrt(df) * v.std()
        details[k] = {
            "gain": result[k],
            "mse": weights(g) @ e,
            "jackknife": result[k] + np.array([-width, width]),
            "people": people(e, g, rng, 5000),
            "wins": sum(gain(e[j].mean(0)) > 0 for j in split(g)),
        }
    v = x[:, 3]
    sims = np.tile(v, (999, 1))
    for j in split(g):
        for block in np.array_split(j[np.argsort(p["tumor"][j], kind="stable")], 4):
            sims[:, block] = rng.permuted(sims[:, block], axis=1)
    errs = ((p["tumorPlus"] + p["loading"] * (sims - v) - y) ** 2) @ weights(g)
    outside = {}
    if small:
        for side in [False, True]:
            h, _, z, tgt = arrays(small, side)
            outside["fromExome" if side else "fromGenome"] = scores(
                h, donor_readout(x, y, g, z, rho), tgt
            )
    return tidy(
        {
            "plan": sha256((HERE / "TISSUE.md").read_bytes()).hexdigest(),
            "train": len(tr),
            "rho": rho,
            "n": len(y),
            "groups": len(split(g)),
            "diseases": len(omitted),
            "outcomes": details,
            "beaten": int(sum(errs > details["added"]["mse"][1])),
            "omit": omitted,
            "other": {"n": len(small), "groups": len({v[1] for v in small}), **outside},
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "tissue.json"
    txt = json.dumps(run(args.folder, args.download), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("tissue transfer differs")
        print("Matched tissue transfer.")
    else:
        path.write_text(txt)
