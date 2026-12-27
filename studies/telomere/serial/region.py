"""Region-held-out test using only three second moment matrices for graph fits."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_serial import fit_network, loss, three_tables
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.longitudinal.adults import FILES as PAIRED
from studies.telomere.tissues.sources import verify

from .sources import HERE

PLAN = "803bb00179e1891caff81f21f874df5548d3296eef46702715b2e54c3c8e8df4"
CHANNELS = [
    "ts_num",
    "pcraju",
    "hbsaju",
    "crsadj",
    "bmi",
    "gripaju",
    "sistolica",
    "diastolica",
]
PRESSURE = [(6, 7)]
ORGAN = PRESSURE + [(2, 5), (1, 5), (3, 6), (2, 6), (1, 3), (2, 3), (2, 4)]
LINKS = (1, 2, 3, 5)
PENALTIES = 10.0 ** np.arange(-4, 3)
NETS = {
    "own": [],
    "pressure": PRESSURE,
    "organ": ORGAN,
    "linked": ORGAN + [(0, i) for i in LINKS],
    "full": list(combinations(range(8), 2)),
}
MODES = [*NETS, "linear", "quadratic"]
GROUPS = {"ts": [0], "pressures": [6, 7], "labs": [0, 1, 2, 3], "joint": list(range(8))}


def panel(folder, download=False):
    import pandas as pd

    path = verify(folder, download, {"creles.dta": PAIRED["creles.dta"]})
    technical = ["yrdna", "inpilot", "bloodfresh"]
    common = [
        "idsujeto",
        "wave",
        "age",
        "male",
        "yrinterv",
        "mointerv",
        "nicoya",
        "antihta",
    ]
    tab = pd.read_stata(
        path / "creles.dta",
        columns=common + technical + CHANNELS,
        convert_categoricals=False,
    )
    a, b = [
        tab.loc[tab.wave == i].set_index("idsujeto").sort_index().astype(float)
        for i in (1, 2)
    ]
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Duplicate visit")
    b = b.reindex(a.index)
    gap = 12 * (b.yrinterv - a.yrinterv) + b.mointerv - a.mointerv
    for v in [a, b]:
        v["gripaju"] -= 10.8 * (1 - v.male)
    eligible = (
        a.notna().all(axis=1)
        & gap.between(18, 30)
        & a.male.eq(b.male)
        & a[CHANNELS].gt(0).all(axis=1)
        & b[CHANNELS].gt(0).all(axis=1)
    )
    a, b = a[eligible], b[eligible]
    if not set(a.nicoya) == {0.0, 1.0}:
        raise ValueError("Region coding")
    for v in (a, b):
        v[CHANNELS[:4]] = np.log(v[CHANNELS[:4]])
    X = a[CHANNELS].to_numpy()
    D = b[CHANNELS].to_numpy() - X
    season = a.mointerv * 2 * np.pi / 12
    z = np.column_stack(
        [
            np.ones(len(a)),
            a.age - 75,
            (a.age - 75) ** 2,
            a.male,
            a.yrinterv - 2005,
            np.sin(season),
            np.cos(season),
            a.antihta,
            a[technical],
        ]
    )
    if not np.isfinite(np.c_[X, D, z]).all():
        raise ValueError("Incomplete data")
    return (X, D, z), a.nicoya.to_numpy().astype(bool)


def residualize(values, tr, te):
    x, d, z = values
    target = np.c_[x, d]
    weights = np.linalg.lstsq(z[tr], target[tr], rcond=None)[0]
    base, change = np.split(target - z @ weights, 2, axis=1)
    scale = base[tr].std(axis=0)
    return [(base[ix] / scale, change[ix] / scale) for ix in (tr, te)]


def moments(x, d):
    return three_tables(*[a.T @ a / len(a) for a in (x, x + d, d)])


def forecast(train, test_x, key, penalty, edges=None):
    x, d = train
    if edges is not None or key in NETS:
        A = fit_network(
            moments(x, d), edges if edges is not None else NETS[key], penalty
        )
        return test_x @ A.T, A
    if key == "quadratic":
        i, j = np.triu_indices(x.shape[1])
        q = x[:, i] * x[:, j]
        scale = q.std(0)

        def z(a):
            return np.c_[
                a, (a[:, i] * a[:, j] - q.mean(0)) / np.where(scale == 0, 1, scale)
            ]

        x, test_x = z(x), z(test_x)
    elif key != "linear":
        raise ValueError(key)
    return test_x @ np.linalg.solve(
        x.T @ x + len(x) * penalty * np.eye(x.shape[1]), x.T @ d
    ), None


def tune(values, tr, key, edges=None):
    fold = np.random.default_rng(270).permutation(len(tr)) % 5
    errors = np.zeros(len(PENALTIES))
    for f in range(5):
        train, (x, d) = residualize(values, tr[fold != f], tr[fold == f])
        for i, v in enumerate(PENALTIES):
            pred, _ = forecast(train, x, key, v, edges)
            errors[i] += np.sum((pred - d) ** 2)
    return PENALTIES[np.argmin(errors)]


def predict(values, tr, te, penalties):
    train, (x, d) = residualize(values, tr, te)
    m = moments(x, d)
    errors = {}
    check = {}
    for key in MODES:
        pred, A = forecast(train, x, key, penalties[key])
        errors[key] = (pred - d) ** 2
        if A is not None:
            test_loss = loss(m, A)
            if abs(test_loss - errors[key].mean()) > 1e-9:
                raise ValueError("Table score mismatch")
            check[key] = test_loss
    return errors, check


def grouped(err):
    return np.stack([err[:, idx].mean(axis=1) for idx in GROUPS.values()], axis=1)


def compare(e1, e0, w, refits, key, control):
    a, b = grouped(e1), grouped(e0)

    def gain(x, y):
        return 100 * (1 - x / y)

    points = gain(a.mean(0), b.mean(0))
    samples = gain(w @ a, w @ b)
    omitted = gain(a.sum(0) - a, b.sum(0) - b)
    sampled = gain(refits[key], refits[control])
    return {
        g: {
            "gain": points[i],
            "test": np.percentile(samples[:, i], [2.5, 97.5]).tolist(),
            "refit": np.percentile(sampled[:, i], [2.5, 97.5]).tolist(),
            "omit": [min(omitted[:, i]), max(omitted[:, i])],
        }
        for i, g in enumerate(GROUPS)
    }


def study(folder, download=False):
    if hashlib.sha256((HERE / "REGION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    values, region = panel(folder, download)
    tr, te = np.flatnonzero(~region), np.flatnonzero(region)
    penalties = {k: tune(values, tr, k) for k in MODES}
    errors, check = predict(values, tr, te, penalties)
    train, (x, d) = residualize(values, tr, te)
    placements = []
    for ids in combinations(range(1, 8), 4):
        edges = ORGAN + [(0, i) for i in ids]
        penalty = tune(values, tr, "linked", edges)
        y, _ = forecast(train, x, "linked", penalty, edges)
        placements.append([np.mean((y[:, 0] - d[:, 0]) ** 2), np.mean((y - d) ** 2)])
    rng = np.random.default_rng(1975)
    w = rng.multinomial(len(te), np.full(len(te), 1 / len(te)), size=5000)
    refits = {k: [] for k in MODES}
    for _ in range(500):
        e, _ = predict(
            values, rng.choice(tr, len(tr)), rng.choice(te, len(te)), penalties
        )
        for k in MODES:
            refits[k].append(grouped(e[k]).mean(axis=0))
    refits = {k: np.array(v) for k, v in refits.items()}
    tests = [
        ("pressure", "own"),
        ("organ", "pressure"),
        ("linked", "own"),
        ("linked", "organ"),
        ("linked", "full"),
        ("linked", "linear"),
        ("linked", "quadratic"),
        ("pressure", "linear"),
    ]
    gain = {
        f"{k}_vs_{c}": compare(errors[k], errors[c], w, refits, k, c) for k, c in tests
    }
    placement = np.array(placements)
    ranks = 1 + (
        placement < np.array([errors["linked"][:, 0].mean(), check["linked"]]) - 1e-10
    ).sum(axis=0)
    passed = (
        all(
            min(
                gain["linked_vs_" + c][g]["test"][0],
                gain["linked_vs_" + c][g]["refit"][0],
            )
            > 0
            and gain["linked_vs_" + c][g]["gain"] >= 2
            for g in ("ts", "joint")
            for c in ("organ", "full", "linear", "quadratic")
        )
        and ranks[0] == 1
    )
    return {
        "plan": PLAN,
        "train": len(tr),
        "test": len(te),
        "penalties": penalties,
        "three_table_mse": check,
        "scales": CHANNELS,
        "mse_by_channel": {k: v.mean(0).tolist() for k, v in errors.items()},
        "group_mse": {
            k: dict(zip(GROUPS, grouped(v).mean(0))) for k, v in errors.items()
        },
        "links": {
            "n": len(placement),
            "ts_rank": int(ranks[0]),
            "joint_rank": int(ranks[1]),
        },
        "comparisons": gain,
        "passed": bool(passed),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    output = (
        json.dumps(
            clean(study(opts.directory, opts.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    dest = HERE / "region.json"
    if opts.check:
        if output != dest.read_text():
            raise SystemExit("Regional scores changed")
        print("Regional scores match.")
    else:
        dest.write_text(output)
