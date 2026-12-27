"""Adversarial ordinal comparators and age-blocked absolute predictions."""

import argparse
import json
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import clones

PLAN = "d70eb445c33575e06b3899391c31df10cfbc28f07543af45bb71619dfffcdc27"


def ridge(x, y, train, held):
    v = x[train]
    m = v.mean(0)
    sd = v.std(0)
    z = (x - m) / np.where(sd > 1e-10, sd, 1.0)
    center = y[train].mean()
    a = z[train]
    b = y[train] - center
    c = np.linalg.solve(
        a @ a.T + len(a) * clones.GRID[:, None, None] * np.eye(len(a)),
        np.broadcast_to(b, (len(clones.GRID), len(a)))[:, :, None],
    )
    return center + z[held] @ a.T @ c[:, :, 0].T


def forecast(x, y, group, held):
    train = ~held
    err = []
    for k in np.unique(group[train]):
        test = (group == k) & train
        v = ridge(x, y, train & ~test, test)
        err.append(((v - y[test, None]) ** 2).sum(0))
    return ridge(x, y, train, held)[:, np.argmin(np.sum(err, axis=0))]


def absolute(pairs, band):
    y = []
    x = []
    age = []
    for (_, a), p in sorted(pairs.items()):
        for row in (p[True], p[False]):
            x.append(row[0][:12])
            y.append(row[1])
            age.append(float(a))
    y = np.array(y)
    d = np.arange(len(y)) // 2
    age = np.array(age)[:, None]
    s = np.tile([1, 0], len(pairs))
    blocks = (age[:, 0] >= 40) if band else d
    designs = {
        "age": age,
        "panel": np.column_stack([age, x]),
        "activity": np.column_stack([age, s]),
        "joint": np.column_stack([age, x, s]),
    }
    pred = {k: np.zeros_like(y) for k in (*designs, "mean", "status")}
    for b in np.unique(blocks):
        held = blocks == b
        for k, m in designs.items():
            pred[k][held] = forecast(m, y, d, held)
        pred["mean"][held] = y[~held].mean()
        for side in (1, 0):
            pred["status"][held & (s == side)] = y[~held & (s == side)].mean()
    return {
        k: {
            "mse": np.mean((v - y) ** 2),
            "mae": np.mean(abs(v - y)),
            "order": int(np.sum((v[::2] - v[1::2]) * (y[::2] - y[1::2]) > 0)),
        }
        for k, v in pred.items()
    }


def ordinal(x, y):
    s = np.ones(len(y))
    forecasts = clones.models(x, y, s)
    votes = []
    for i, a in enumerate(x):
        train = np.arange(len(x)) != i
        direction = np.sign(x[train].T @ np.sign(y[train]))
        votes.append(np.sign(direction @ a) * np.mean(abs(y[train])))
    forecasts["vote"] = np.array(votes)
    result = {
        k: {"mse": np.mean((v - y) ** 2), "order": int(np.sum(v * y > 0))}
        for k, v in forecasts.items()
    }
    for n in (1, 3):
        count = 0
        total = 0
        for cols in combinations(range(x.shape[1]), n):
            for signs in product([-1, 1], repeat=n):
                count += int(np.all((x[:, cols] @ signs) * y > 0))
                total += 1
        result[str(n)] = {"perfect": count, "tested": total}
    return result


def inventory(doc):
    """Reconcile the published screen and the selected pairs, without exposing IDs."""

    def rows(name):
        return [
            [
                "".join(c.itertext()).strip()
                for c in r.findall("td")
                if not c.get("rowspan")
            ]
            for r in doc.find(f".//table-wrap[@id='{name}']//tbody").iter("tr")
        ]

    screen = {}
    for key, detected, mean, maximum in rows("T1"):
        n = int(key.split("=")[1].split(")")[0])
        screen[key[0]] = (
            n,
            int(detected.split()[0]),
            float(mean.split("±")[0]),
            float(maximum),
        )
    joined = [
        (*screen[k[0]], float(level))
        for k, age, level, *_ in rows("T2")
        if level != "—"
    ]
    return {
        "screened": sum(v[0] for v in screen.values()),
        "positive": sum(v[1] for v in screen.values()),
        "possible_opposite_pairs": sum(n * (total - n) for total, n, *_ in joined),
        "above_stated_mean": sum(int(r > m) for _, _, m, _, r in joined),
        "above_stated_max": sum(int(r > high) for _, _, _, high, r in joined),
    }


def run(cache, download=False):
    if sha256((clones.HERE / "SPECIFICITY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan")
    doc = clones.fetch(cache, download)
    pairs = clones.read_pairs(doc)
    x, y, seen = clones.contrasts(doc)
    age = np.array([float(k[1]) for k in sorted(pairs)])
    band = age >= 40
    cv = np.array([np.mean(y[band != b]) for b in band])
    suspect = np.array(
        [[p[True][j] - p[False][j] for j in (2, 3)] for _, p in sorted(pairs.items())]
    )
    ref = y[seen].mean()
    cut = next(
        (
            k
            for k in range(100)
            if (2 * ref * y[~seen] - ref**2).sum() <= k * (2 * ref * y.mean() + ref**2)
        ),
        None,
    )
    return {
        "plan": PLAN,
        "screen": inventory(doc),
        "band_gap_mse": np.mean((y - cv) ** 2),
        "band_gap_mae": np.mean(abs(y - cv)),
        "absolute_donor": absolute(pairs, False),
        "absolute_band": absolute(pairs, True),
        "ordinal": ordinal(np.sign(np.nan_to_num(x)), y),
        "suffix_smaller_hits": int(np.sum(suspect[:, 0] * y < 0)),
        "listed_first_hits": int(np.sum(suspect[:, 1] * y < 0)),
        "hypothetical_reversals": cut,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = run(args.cache, args.download)
    if args.check:
        from ..clocklink.replay import compare_json

        compare_json(
            json.loads(json.dumps(out, allow_nan=False)),
            json.loads((clones.HERE / "specificity.json").read_text()),
        )
        print(
            "Stronger ordinal models, identifier diagnostics and age-blocked checks reproduced."
        )
    else:
        print(json.dumps(out, allow_nan=False, indent=2))
