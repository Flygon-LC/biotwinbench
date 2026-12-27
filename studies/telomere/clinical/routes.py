"""Check a fixed two-marker summary in a separate primary tumor series."""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from .evaluate import HERE, clean
from .sources import FILES, verify

PLAN = "62803a1824fb6e4f77647dfa632cec5d0c40a01ced76eeca87130c9efbc592e9"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9508734.1/13578_2022_896_MOESM"
INPUTS = {
    "22424629.xlsx": FILES["22424629.xlsx"],
    "m1.xlsx": (
        PMC + "1_ESM.xlsx",
        "e8f3b1d0a866eee5fad178ae80cba478c6a509838ee0730c4308698da0b30b6f",
    ),
    "m2.xlsx": (
        PMC + "2_ESM.xlsx",
        "4604d4c7bd0312b352fb7a42c5cfa43e901ff69eed150d01b5684f82ee6e3105",
    ),
}


def load(folder, download, *, with_series=False):
    from openpyxl import load_workbook

    tables = []
    for name, (url, digest) in INPUTS.items():
        path = folder / name
        verify(path, url, digest, download)
        with closing(load_workbook(path, read_only=True, data_only=True)) as b:
            records = list(b.worksheets[0].values)[1:]
            if name == "22424629.xlsx":
                records = [r for r in records if r[30] is not None]
            if len({r[0] for r in records if r[0]}) != len(records):
                raise ValueError("Study identifiers")
            tables.append({r[0]: r for r in records})
    cog, clinical, markers = tables
    if clinical.keys() != markers.keys() or len(markers) != 68:
        raise ValueError("Sample mismatch")
    us = np.array(
        [
            [
                r[17] / 365.25,
                r[14] == "Male",
                r[24] == "Stage 4",
                r[24] == "Stage 4s",
                r[25] == "Amplified",
                r[6],
                r[10],
                r[21],
                r[20] == "Dead",
            ]
            for r in cog.values()
            if r[30] is not None and r[25] != "Unknown"
        ],
        float,
    )
    eu = np.array(
        [
            [
                r[3] / 12,
                r[5] == "male",
                r[4] == 4,
                r[4] == 5,
                r[2] == "amplified",
                markers[k][10],
                markers[k][8],
                r[8] * 365.25 if r[8] is not None else -1,
                r[9] == "yes",
            ]
            for k, r in clinical.items()
            if markers[k][8] is not None
        ],
        float,
    )
    if (len(us), len(eu)) != (133, 64) or not all(
        np.isfinite(a).all() for a in [us, eu]
    ):
        raise ValueError("Unexpected eligibility")
    if with_series:
        series = np.array(
            [markers[k][3].strip() for k in clinical if markers[k][8] is not None]
        )
        if set(series) != {"GSE49711", "GSE211653"} or sum(series == "GSE49711") != 42:
            raise ValueError("Series changed")
        return us, eu, series
    return us, eu


def make(a, year):
    age, male, stage, special, amp, c, t, time, death = a.T
    older = age >= 1.5
    base = np.c_[
        np.log1p(age), older, male, stage, special, amp, stage * older, stage * amp
    ]
    designs = sim.route_features(base, c, t)
    known = time >= 0
    y, w = sim.horizon(time[known], death[known], year)
    return {k: x[known][w > 0] for k, x in designs.items()}, y[w > 0]


def compare(train, test, year=5, tune=False, brief=False):
    a, y = make(train, year)
    b, u = make(test, year)
    w, v = np.ones(len(y)), np.ones(len(u))
    pred = {}
    penalties = {}
    for key in a:
        lam = penalties[key] = sim.tune(a[key], y, w) if tune else 0.05
        model = sim.fit(a[key], y, w, lam)
        pred[key] = model.probability(b[key])
        if key == "routes" and not brief:
            x = b[key]
            shuffled = sim.reassign(
                model, x, 8, x[:, 1] + x[:, 3] * 2 + x[:, 5] * 4, u, v
            )
    err = {k: np.mean((p - u) ** 2) for k, p in pred.items()}
    gains = {
        k: 100 * (1 - err["routes"] / value)
        for k, value in err.items()
        if k != "routes"
    }
    if brief:
        return gains
    return {
        "train": len(y),
        "test": len(u),
        "penalties": penalties,
        "scores": {k: sim.measure(u, v, p) for k, p in pred.items()},
        "gain": gains,
        "shuffle": shuffled,
    }


def run(folder, download=False):
    if sha256((HERE / "ROUTES.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    a, b = load(folder, download)
    main = compare(a, b)
    out = {
        "plan": PLAN,
        "main": main,
        "reverse": compare(b, a),
        "tuned": compare(a, b, tune=True),
        "three": compare(a, b, 3),
        "omit": compare(a[a[:, 3] == 0], b[b[:, 3] == 0]),
    }
    rng = np.random.default_rng(770)
    draws = [
        compare(
            a[rng.integers(len(a), size=len(a))],
            b[rng.integers(len(b), size=len(b))],
            brief=True,
        )
        for _ in range(2000)
    ]
    bounds = out["range"] = {
        k: np.quantile([d[k] for d in draws], [0.025, 0.975]).tolist()
        for k in main["gain"]
    }
    out["met"] = bool(
        main["gain"]["clinical"] > 5
        and main["scores"]["routes"]["auc"] > main["scores"]["clinical"]["auc"]
        and min(bounds[k][0] for k in ["clinical", "content", "rna"]) > 0
        and min(out[k]["gain"]["clinical"] for k in ["reverse", "tuned", "omit"]) > 0
        and main["shuffle"]["tail"] < 0.025
    )
    out["specific"] = (
        out["met"] and min(bounds[k][0] for k in ["linear", "flexible", "max"]) > 0
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    target = HERE / "routes.json"
    if args.check:
        if content != target.read_text():
            raise SystemExit("Two-marker summary changed")
        print("Two-marker transfer reproduced.")
    else:
        target.write_text(content)
