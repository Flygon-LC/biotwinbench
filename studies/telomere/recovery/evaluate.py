"""Replay the unranked living-donor CT recovery study."""

import argparse
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_recovery import deficit, predict
from studies.telomere.tissues.sources import verify

HERE = Path(__file__).resolve().parent
PLAN = "c6f46a6366c633a29520562af3be7ff67a3a610269c8b34e8e9238b337c3c151"
FILE = {
    "donor-liver.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC6405121.1/pone.0213462.s001.xlsx",
        "d3348edcfb04cadf97ab5d429568c9b6a2c89135c43bccbf50318ab6a93546a6",
    )
}
COMPARE = {
    "geometry": ("base", "geometric"),
    "blood": ("geometric", "blood"),
    "tissue": ("geometric", "liver"),
    "liver_addition": ("blood", "linked"),
    "only_length": ("no_length", "linked"),
}


def parse(rows):
    if rows[1][18:23] != (
        "ERI",
        "B-RTL, X100000",
        "B-RGL, X10000",
        "L-RTL, X100000",
        "L-RGL, X10000",
    ):
        raise ValueError("Outcome or assay labels changed")
    group = []
    for row in rows[2:]:
        if row[4] == "Posterior sector":
            continue
        if row[4] not in ("Left liver", "Right liver") or row[2] not in ("M", "F"):
            raise ValueError("Unknown group")
        group.append(
            [
                row[1],
                row[2] == "M",
                row[3],
                row[4] == "Right liver",
                row[5] / 100,
                *row[6:13],
                *row[18:23],
            ]
        )
    data = np.asarray(group, float)
    if not np.isfinite(np.delete(data, 2, axis=1)).all():
        raise ValueError("Missing mandatory data")
    return data


def load(folder, download=False):
    import openpyxl

    folder = verify(folder, download, FILE)
    book = openpyxl.load_workbook(
        folder / "donor-liver.xlsx", read_only=True, data_only=True
    )
    try:
        data = parse(list(book.active.iter_rows(max_col=23, values_only=True)))
    finally:
        book.close()
    if len(data) != 54 or data[:, 3].sum() != 24:
        raise ValueError("Sample count changed")
    return data


def design(data, absolute=False):
    base = data[:, :12]
    r, s = base[:, 4:6].T
    y = data[:, 12] * (r if absolute else 1.0)
    extra = deficit(r, s, absolute)
    geo = np.column_stack([base, extra])
    blood = np.column_stack([geo, data[:, 13:15]])
    inputs = {
        "base": base,
        "geometric": geo,
        "blood": blood,
        "liver": np.column_stack([geo, data[:, -2:]]),
        "no_length": np.column_stack([blood, data[:, -1]]),
        "linked": np.column_stack([blood, data[:, -2:]]),
    }
    return y, base[:, 3].astype(bool), extra[:, 0], inputs


@lru_cache(maxsize=4)
def weights(indicators):
    right = np.array(indicators)
    rng = np.random.default_rng(123508)
    draws = np.zeros((5000, len(right)))
    for side in (right, ~right):
        n = int(side.sum())
        if n:
            draws[:, side] = rng.multinomial(n, np.full(n, 1 / n), size=5000)
    return draws


def comparison(old, new, right):
    draws = weights(tuple(right))
    delta = 100 * (1 - draws @ new / (draws @ old))
    point = 100 * (1 - new.sum() / old.sum())
    omit = 100 * (1 - (new.sum() - new) / (old.sum() - old))
    scores = {
        "gain": point,
        "interval": np.percentile(delta, [2.5, 97.5]).tolist(),
        "worst_omit": min(omit),
        "wins": int((new < old).sum()),
    }
    for name, mask in [("left", ~right), ("right", right)]:
        if mask.any():
            scores[name] = 100 * (1 - new[mask].sum() / old[mask].sum())
    return scores


def reference(data, absolute=False):
    y, right, x, _ = design(data, absolute)
    preds = {}
    for key, features in [
        ("mean", [np.ones(len(y))]),
        ("side", [np.ones(len(y)), right]),
        ("fraction", [np.ones(len(y)), data[:, 4]]),
        ("common", [x]),
    ]:
        a = np.column_stack(features)
        pred = np.empty_like(y)
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            pred[i] = a[i] @ np.linalg.lstsq(a[keep], y[keep], rcond=None)[0]
        preds[key] = pred
    return {
        "rmse": {k: np.sqrt(np.mean((p - y) ** 2)) for k, p in preds.items()},
        "gain": {
            k: comparison((p - y) ** 2, (preds["common"] - y) ** 2, right)
            for k, p in preds.items()
            if k != "common"
        },
    }


def analyze(data, absolute=False, opposite=False, focus=False):
    y, right, _, features = design(data, absolute)
    out = {}
    for name, nonlinear in [("linear", False), ("quadratic", True)]:
        loss = {}
        metrics = {}
        for method, x in features.items():
            if focus and method not in ("linked", "blood"):
                continue
            pred, sub = predict(
                x, y, nonlinear, right, opposite, method == "linked" and not opposite
            )
            loss[method] = (pred - y) ** 2
            metrics[method] = {
                "rmse": np.sqrt(np.mean(loss[method])),
                "mae": np.mean(abs(pred - y)),
                "bias": np.mean(pred - y),
            }
            if sub is not None:
                loss["other"] = sub
        pairs = {
            k: comparison(loss[a], loss[b], right)
            for k, (a, b) in COMPARE.items()
            if a in loss and b in loss
        }
        if "other" in loss:
            pairs["substitution"] = comparison(loss["other"], loss["linked"], right)
        out[name] = {"errors": metrics, "tests": pairs}
    return out


def study(data):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Analysis plan differs")
    right = data[data[:, 3] == 1]
    x, y = right[:, -2], right[:, 12]
    slope, intercept = np.polyfit(x, y, 1)
    out = {
        "plan": PLAN,
        "n": len(data),
        "right_n": len(right),
        "right_source_check": {
            "slope": slope,
            "intercept": intercept,
            "r2": np.corrcoef(x, y)[0, 1] ** 2,
        },
        "simple": reference(data),
        "simple_original": reference(data, True),
        "primary": analyze(data),
        "original": analyze(data, absolute=True),
        "other_side": analyze(data, opposite=True, focus=True),
        "right_only": analyze(right, focus=True),
    }
    gates = []
    for name in ("linear", "quadratic"):
        a = out["primary"][name]["tests"]
        t = a["liver_addition"]
        gates.extend(
            [
                t["gain"] >= 5,
                t["interval"][0] > 0,
                t["left"] > 0,
                t["right"] > 0,
                a["substitution"]["gain"] > 0,
                out["original"][name]["tests"]["liver_addition"]["gain"] > 0,
            ]
        )
    out["passed"] = all(gates)
    return out


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6)
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = (
        json.dumps(
            clean(study(load(args.folder, args.download))), allow_nan=False, indent=2
        )
        + "\n"
    )
    path = HERE / "results.json"
    if args.check:
        if result != path.read_text():
            raise SystemExit("Liver recovery replay mismatch")
        print("Liver recovery replay matches.")
    else:
        path.write_text(result)
