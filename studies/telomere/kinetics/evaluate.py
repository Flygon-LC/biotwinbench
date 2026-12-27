"""Run the time-ordered and cutoff checks, retaining only end-level summaries."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_kinetics import forecast, fractions

from .sources import CHROM, LABELS, TIMES, read

ROOT = Path(__file__).resolve().parent
LOCK = "a33fbd50864474ad8cb2bac7968630fefd2069442457b0d516a39400c216aeeb"


def paired(a, b, groups):
    rng = np.random.default_rng(317944)
    g, ix = np.unique(groups, return_inverse=True)
    w = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=10000)[:, ix]
    x, y = a.mean(0), b.mean(0)
    deletion = (g[:, None] != groups).astype(float)

    def pct(weights):
        return 100 * (1 - weights @ x / (weights @ y))

    drop = pct(deletion)
    return {
        "gain": 100 * (1 - a.sum() / b.sum()),
        "bounds": np.percentile(pct(w), [2.5, 97.5]).tolist(),
        "omit": [drop.min(), drop.max()],
        "by_stage": (100 * (1 - a.sum(1) / b.sum(1))).tolist(),
    }


def swap_p(y, start, pred, groups):
    # Swap the two forecast increments, preserving starting fractions.
    deltas = []
    for k in np.unique(groups):
        mask = groups == k
        if mask.sum() != 2:
            continue
        h = pred[:, mask] - start[:, mask]
        change = y[:, mask] - start[:, mask]
        deltas.append(((change - h[:, ::-1]) ** 2 - (change - h) ** 2).sum())
    costs = np.zeros(1)
    for v in deltas:
        costs = np.r_[costs, costs + v]
    return float(np.mean(costs <= 1e-12))


def measure(y, out, groups):
    err = {k: (p - y) ** 2 for k, p in out.items()}
    pairs = {
        k: paired(err["transport"], v, groups)
        for k, v in err.items()
        if k != "transport"
    }
    swap = swap_p(y, out["repeat"], out["transport"], groups)
    return {
        "rmse_pp": {k: 100 * np.sqrt(v.mean()) for k, v in err.items()},
        "paired": pairs,
        "swap_p": swap,
        "passed": bool(
            swap < 0.05
            and all(
                p["gain"] >= 5 and p["bounds"][0] > 0 and min(p["by_stage"]) > 0
                for p in pairs.values()
            )
        ),
    }


def trial(data, split, c):
    out, fit = forecast(data[:split], TIMES[:split], TIMES[split:], CHROM, c)
    y = fractions(data[split:], c)
    return {
        "split": split,
        "cutoff": c,
        "fit": fit,
        "forecast": {k: p.tolist() for k, p in out.items()},
        "actual": y.tolist(),
        "labels": LABELS,
        **measure(y, out, CHROM),
    }


def clean(d):
    return json.loads(
        json.dumps(d, allow_nan=False), parse_float=lambda s: round(float(s), 9)
    )


def study(data):
    if sha256((ROOT / "PLAN.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Plan changed")
    return clean(
        {
            k: trial(data, s, c)
            for k, s, c in [
                ("main", 4, 1000),
                ("low", 4, 500),
                ("high", 4, 2000),
                ("early", 3, 1000),
            ]
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.folder.resolve().is_relative_to(ROOT.parents[2]):
        raise ValueError("Store public inputs outside checkout")
    result = study(read(args.folder, args.download))
    f = ROOT / "results.json"
    if args.check:
        if result != json.loads(f.read_text()):
            raise ValueError("Forecast mismatch")
        print("Time and cutoff forecasts reproduce")
    else:
        f.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
