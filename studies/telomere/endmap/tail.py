"""Test the lowest quartile of the measured distribution with unseen measurements."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_endmap import consensus, shortest
from biotwinbench.simulators.telomere_tail import (
    MODELS,
    features,
    forecast,
    measurements,
    ranks,
    refit,
)
from studies.telomere.inheritance.evaluate import clean

from .depth import BLOCKS, fetch, observations, thin
from .imaging import PLAN, check_plan
from .sources import ARMS, HERE, TABLES, read_table, verify
from .transfer import load

FILES = {}
for i, h in enumerate(
    [
        "86c9a0be9c58dde050d0ef9d9b87f718f03648d6f56d3e3006f521eb1c7522e8",
        "0238108e1fe067ddceadd314471cc419d818fe424f513799e72055d46287bd96",
    ],
    4,
):
    file = f"41467_2024_48917_MOESM{i}_ESM.xlsx"
    FILES[file] = (f"https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/{file}", h)


def panel(values, maps, ids, rng):
    mask = np.array([min(len(row[i]) for row in values) >= 20 for i in range(len(ids))])
    if mask.sum() < 6:
        raise ValueError("Not enough shared arms")
    data = np.stack(
        [
            np.stack([thin(row[i], rng, 100) for i in np.flatnonzero(mask)], axis=1)
            for row in values
        ]
    )
    summary = measurements(data[..., :10])
    y = ranks(np.percentile(data[..., 10:], 25, axis=-1))
    x = features(summary, consensus(ranks(maps[mask].T).T))
    return x, y, summary, ids[mask]


def fit_donors(x, y, s, ids, hold):
    keep = np.arange(len(y)) != hold
    fits = {k: refit(x[keep], y[keep], k) for k in MODELS}
    out = forecast(fits, x[hold], s[hold], ids)
    out["population"] = np.broadcast_to(y[keep].mean((0, 1)), y[hold].shape)
    return out


def score(out, y, ids, external=False):
    if any(a.shape != y.shape or not np.isfinite(a).all() for a in out.values()):
        raise ValueError("Unexpected predictions")
    rng = np.random.default_rng(5512)
    unit = ids // 2 if external else np.arange(len(y))
    groups, ind = np.unique(unit, return_inverse=True)
    m = len(groups)
    w = rng.multinomial(m, [1 / m] * m, size=10000)[:, ind]
    err = {k: (v - y) ** 2 for k, v in out.items()}
    hit = np.array([shortest(z) for z in y.reshape(-1, len(ids))])
    recall = {
        k: np.sum(hit * np.array([shortest(z) for z in v.reshape(-1, len(ids))]))
        / (len(hit) * (len(ids) // 3))
        for k, v in out.items()
    }

    def delta(model, control):
        a, b = (
            err[k].mean(axis=(0, 1) if external else (1, 2)) for k in (model, control)
        )
        sums = w @ b
        if min(sums) <= 0:
            raise ValueError("No comparison variance")
        change = 100 * (1 - w @ a / sums)
        return {
            "gain": 100 * (1 - a.sum() / b.sum()),
            "paired": np.percentile(change, [2.5, 97.5]).tolist(),
            "wins": sum(int(a[unit == u].sum() < b[unit == u].sum()) for u in groups),
        }

    comparisons = [
        ("full", c)
        for c in ("base", "spread", "q25", "normal", "swap", "mean", "fixed", "map")
    ] + [("spread", "base"), ("full2", "base2")]
    if not external:
        comparisons += [("arms_map", "arms"), ("full", "population"), ("full", "arms")]
    return {
        "ends": len(ids),
        "units": m,
        "mse": {k: v.mean() for k, v in err.items()},
        "recall": recall,
        "comparisons": {a + "_vs_" + b: delta(a, b) for a, b in comparisons},
    }


def internal(x, y, summary, ids):
    rows = [fit_donors(x, y, summary, ids, i) for i in range(len(y))]
    pred = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    return score(pred, y, ids)


def series(path, group):
    import openpyxl

    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(w.active.values)
        columns = next(rows)
        ix = columns.index(group)
        panel = {}
        for row in rows:
            t = row[ix]
            arm = row[columns.index("Chromosome")] + row[columns.index("Arm")].lower()
            record = panel.setdefault(t, {})
            if arm in record:
                raise ValueError("Duplicate arm")
            record[arm] = [
                row[columns.index(k)]
                for k in ("Reads", "Mean", "Median", "Q25", "SD", "IQR")
            ]
    finally:
        w.close()
    keys = (
        [1, 2]
        if group == "Replicate"
        else ["E6E7_" + s for s in ["66.2", "68.7", "71.4", "85.0", "96.0", "106.1"]]
    )
    if set(panel) != set(keys) or any(set(x) != set(ARMS) for x in panel.values()):
        raise ValueError("Unexpected series")
    return np.array([[panel[t][a] for a in ARMS] for t in keys], float)


def external(fits, data, maps, ids):
    rows = data[:, ids, :]
    keep = ((rows[..., 0] > 0) & np.isfinite(rows).all(-1)).all(0)
    if keep.sum() < 6:
        raise ValueError("Sparse sample")
    ids = ids[keep]
    rows = rows[:, keep, 1:]
    inputs = rows[0]
    x = features(inputs, consensus(ranks(maps[keep].T).T))
    out = forecast(fits, x, inputs, ids)
    y = ranks(rows[1:, :, 2])[:, None, :]
    pred = {k: np.broadcast_to(v, y.shape) for k, v in out.items()}
    result = score(pred, y, ids, True)
    if len(y) > 1:
        result["visits"] = [
            score({k: v[i : i + 1] for k, v in pred.items()}, y[i : i + 1], ids, True)
            for i in range(len(y))
        ]
    return result


def gates(res):
    def tests(case, control, threshold=0):
        v = res[case]["comparisons"]["full_vs_" + control]
        return v["gain"] >= threshold and v["paired"][0] > 0

    checks = ("fibroblast", "replicate", "later")
    map_gain = all(
        tests(k, "spread", 10) and res[k]["comparisons"]["full_vs_swap"]["gain"] > 0
        for k in checks
    )
    arm_gain = res["fibroblast"]["comparisons"]["arms_map_vs_arms"]["gain"] > 0
    individual = (
        tests("fibroblast", "population")
        and tests("fibroblast", "q25")
        and all(res[k]["comparisons"]["full_vs_q25"]["gain"] > 0 for k in checks[1:])
    )
    return {"added_map": map_gain and arm_gain, "individual": individual}


def study(folder, download=False):
    check_plan()
    _, maps, ids, _ = load(folder, download)
    verify(folder, download, FILES)
    rng = np.random.default_rng(2954)
    result = {}
    for label, b, t in zip(("fibroblast", "ipsc"), BLOCKS, TABLES, strict=True):
        table = read_table(folder / t)
        obs = observations(fetch(folder, b, download), b[0], table)
        values = [[obs[name, ARMS[i]] for i in ids] for name, _ in table]
        x, y, s, idx = panel(values, maps, ids, rng)
        result[label] = internal(x, y, s, idx)
        if label == "fibroblast":
            fits = {k: refit(x, y, k) for k in MODELS if not k.startswith("arms")}
    for label, group, path in zip(
        ("replicate", "later"), ("Replicate", "Cell_line"), FILES, strict=True
    ):
        result[label] = external(fits, series(folder / path, group), maps, ids)
    return {"plan": PLAN, "passed": gates(result), "results": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = (
        json.dumps(clean(study(o.directory, o.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "tail.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Tail comparison changed")
        print("Tail comparison matches.")
    else:
        path.write_text(body)
