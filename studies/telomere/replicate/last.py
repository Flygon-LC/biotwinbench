"""Use previously excluded people to check assay disagreement. No row export."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators.telomere_replicate import moments, solve, target
from biotwinbench.simulators.telomere_terra import split, weights

from .evaluate import bootstrap, gain, interval, people, tidy
from .ratio import merge
from .sources import match, measures, tcga

HERE = Path(__file__).parent


def final_panel(folder):
    with closing(
        load_workbook(folder / "table1.xlsx", read_only=True, data_only=True)
    ) as w:
        u = list(w["Unpaired Set"].iter_rows(min_row=2, values_only=True))
        r = list(w["Replicate Samples"].iter_rows(min_row=2, values_only=True))
        d = measures(r)
        pairs = list(w["Replicate Pairs"].iter_rows(min_row=2, values_only=True))
    with closing(
        load_workbook(folder / "ddr.xlsx", read_only=True, data_only=True)
    ) as w:
        dd = {v[1] for v in w.worksheets[7].iter_rows(min_row=5, values_only=True)}
    eligible = dd.intersection(v[2] for v in u)
    excluded = {v[2] for v in pairs if v[5] == "WGS vs LPS"}
    types = defaultdict(set)
    for v in u + r:
        types[v[1]].add(v[3])
    excluded.update(k for k, v in types.items() if {"NB", "TP", "NT"} <= v)
    selected = {}
    for v in sorted(
        pairs,
        key=lambda v: (
            ["TP-NB", "TP-NT", "TM-NB", "TB-NT"].index(v[3]),
            v[7] != "WGS",
            v[8],
            v[9],
            v[13],
            v[14],
        ),
    ):
        if v[5] in ("WGS vs WXS", "LPS vs WXS"):
            selected.setdefault(v[2], v)

    def group(v):
        return "/".join(v[k] for k in (3, 7, 0, 6, 11))

    previous = Counter(group(v) for v in selected.values() if v[1] in eligible)
    scored = {
        k for k, v in selected.items() if v[1] in eligible and previous[group(v)] >= 10
    }
    if len(scored) != 1423:
        raise ValueError("earlier inventory changed")
    candidates = {k: v for k, v in selected.items() if k not in excluded | scored}
    size = Counter(group(v) for v in candidates.values())
    final = [v for v in candidates.values() if size[group(v)] >= 4]
    if not final or {v[2] for v in final} & (scored | excluded):
        raise ValueError("invalid cohort")
    z = np.array([match(v, d) for v in final])
    return {
        "site": np.array([v[0] for v in final]),
        "g": np.array([group(v) for v in final]),
        "tumor": z[:, 0],
        "blood": z[:, 1],
        "xtumor": z[:, 2],
        "xblood": z[:, 3],
    }


def views(d, correct):
    b = target(d, "blood")
    c = target(d, "xblood")
    t = target(d, "xtumor")
    y = target(d, "tumor")

    def cols(*v):
        return np.column_stack((t, *v) if correct else v)

    return {
        "mean": cols((b + c) / 2),
        "both": cols((b + c) / 2, b - c),
        "difference": cols(b - c),
        "raw": cols(b, c),
    }, y if correct else y - t


def assess(s, d, correct):
    rng = np.random.default_rng(1603)
    a, y = views(s, correct)
    b, u = views(d, correct)
    w = weights(d["g"])
    sw = bootstrap(s, rng, 2000)
    dw = bootstrap(d, rng, 2000)
    errs = {"zero": u**2}
    draws = {"zero": dw @ np.array([np.mean(u[i] ** 2) for i in split(d["g"])])}
    for k, x in a.items():
        z = b[k]
        m = moments(x, y, s["g"])
        coef = solve(m.mean(0))
        preds = z @ coef
        errs[k] = (preds - u) ** 2
        refits = solve(np.einsum("ij,jkl->ikl", sw, m))
        beta = np.column_stack([refits, -np.ones(len(refits))])
        h = np.einsum("ij,jkl->ikl", dw, moments(z, u, d["g"]))
        draws[k] = np.einsum("ij,ijk,ik->i", beta, h, beta)
        if k == "both":
            sims = np.tile(z[:, -1], (999, 1))
            for i in split(d["g"]):
                sims[:, i] = rng.permuted(sims[:, i], axis=1)
            shuffled = ((preds - u + coef[-1] * (sims - z[:, -1])) ** 2) @ w
    cmp = {}
    for k, v in errs.items():
        if k == "both":
            continue
        e = np.column_stack([v, errs["both"]])
        cmp[k] = {
            "gain": gain(w @ e),
            "refit": interval(np.column_stack([draws[k], draws["both"]])),
            "people": people(e, d["g"], rng),
        }
    e = np.column_stack([errs["mean"], errs["both"]])
    vals = []
    for j in np.unique(d["site"]):
        keep = d["site"] != j
        vals.append(gain(weights(d["g"][keep]) @ e[keep]))
    return {
        "over": cmp,
        "mse": w @ e,
        "omitRange": [min(vals), max(vals)],
        "wins": sum(gain(e[i].mean(0)) > 0 for i in split(d["g"])),
        "beaten": int((shuffled > w @ errs["both"]).sum()),
    }


def run(folder):
    data, _ = tcga(folder, False)
    s = merge(data)
    d = final_panel(folder)
    return tidy(
        {
            "plan": sha256((HERE / "LAST.md").read_bytes()).hexdigest(),
            "n": len(d["g"]),
            "groups": len(split(d["g"])),
            "diseases": len(split(d["site"])),
            "disagreement": assess(s, d, False),
            "correction": assess(s, d, True),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "last.json"
    txt = json.dumps(run(args.folder), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("additional check differs")
        print("Matched last donor check.")
    else:
        path.write_text(txt)
