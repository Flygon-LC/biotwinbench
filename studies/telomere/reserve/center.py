"""Try to reproduce a perfect six-pair ordering without telomerase status."""

import argparse
import json
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import clones

PLAN = "1501384f8b460f926b790c13c70f57435a78c9b051a5cd40e343a3bd1b0eea33"


def choose(x, y, s, train):
    predictions = []
    for marker in x.transpose(2, 0, 1):
        middle = np.unique(marker[train].mean(1))
        centers = (middle[1:] + middle[:-1]) / 2
        diff = marker[:, 0] - marker[:, 1]
        # sign of the difference of squared distances. Preserves exact ties.
        flag = np.sign(
            np.column_stack((diff, diff[:, None] * (marker.mean(1)[:, None] - centers)))
        )
        f = flag[train]
        coef = (f.T @ y[train]) / np.maximum(1.0, np.sum(f * f, 0))
        loss = ((f * coef - y[train, None]) ** 2).sum(0)
        best = np.flatnonzero(loss <= loss.min() + 1e-9)[0]
        predictions.append(coef[best] * flag[:, best])
    predictions.append(s * (s[train] @ y[train]) / train.sum())
    return np.array(predictions).T


def validate(x, y, s, group):
    out = np.zeros((len(y), x.shape[2] + 3))
    for g in np.unique(group):
        test = group == g
        pred = choose(x, y, s, ~test)
        out[test, :-2] = pred[test]
        scores = []
        for k in np.flatnonzero(~test):
            inside = (~test) & (np.arange(len(y)) != k)
            scores.append((choose(x, y, s, inside)[k] - y[k]) ** 2)
        loss = np.sum(scores, 0)
        for slot, err in [(-2, loss[:-1]), (-1, loss)]:
            selected = np.flatnonzero(err <= err.min() + 1e-9)
            out[test, slot] = pred[test][:, selected].mean(1)
    return out


def run(cache, download=False):
    if sha256((clones.HERE / "CENTER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan")
    doc = clones.fetch(cache, download)
    pairs = sorted(clones.read_pairs(doc).items())
    names = [
        "".join(k.itertext()).replace(" ", "").strip()
        for k in doc.find(".//table-wrap[@id='T3']//thead").iter("th")
    ][2:14]
    x = np.array([[p[True][0][:12], p[False][0][:12]] for k, p in pairs])
    if not np.isfinite(x).all():
        raise ValueError("missing marker")
    age = np.array([float(k[1]) for k, p in pairs])
    y = np.array([p[True][1] - p[False][1] for k, p in pairs])
    out = {"plan": PLAN}
    for key, g in (("donor", np.arange(len(y))), ("band", age >= 40)):
        res = validate(x, y, np.ones(len(y)), g)
        out[key] = {}
        for k, v in zip(
            names + ["activity", "nested", "nested_with_activity"], res.T, strict=True
        ):
            out[key][k] = {
                "mse": np.mean((v - y) ** 2),
                "mae": np.mean(abs(v - y)),
                "order": int(np.sum(v * y > 0)),
            }
    # Follow-up after identifying CD73 and CD105 on single-donor exclusion.
    out["splits"] = {}
    for n in range(1, 5):
        tests = list(combinations(range(len(y)), n))
        residual = []
        correct = []
        for test in tests:
            held = np.isin(np.arange(len(y)), test)
            est = choose(x, y, np.ones(len(y)), ~held)[held]
            residual.append(est - y[held, None])
            correct.append(est * y[held, None] > 0)
        out["splits"][str(n)] = {
            k: {
                "correct": int(np.sum(np.array(correct)[:, :, j])),
                "calls": n * len(tests),
                "splits": len(tests),
                "mae": np.mean(abs(np.array(residual)[:, :, j])),
                "mse": np.mean(np.array(residual)[:, :, j] ** 2),
            }
            for j, k in enumerate(names + ["activity"])
        }
    # Exploratory sign enumeration. Refit centers each time, preserving gap sizes.
    wins = []
    for flips in product((-1, 1), repeat=len(y)):
        t = y * np.array(flips)
        held = np.array(
            [
                choose(x, t, np.ones(len(y)), np.arange(len(y)) != i)[i]
                for i in range(len(y))
            ]
        )
        wins.append((held * t[:, None] > 0).all(0))
    perfect = np.array(wins)
    out["sign_enumeration"] = {
        "assignments": len(wins),
        "activity": int(perfect[:, -1].sum()),
        "any_marker": int(perfect[:, :-1].any(1).sum()),
        "two_or_more_markers": int((perfect[:, :-1].sum(1) >= 2).sum()),
    }
    return out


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
            json.loads((clones.HERE / "center.json").read_text()),
        )
        print("All 12 alternative markers and both nested selectors reproduced.")
    else:
        print(json.dumps(out, allow_nan=False, indent=2))
