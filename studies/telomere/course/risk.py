"""Examine progression and relapse with an unspecified baseline hazard."""

import argparse
import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_course import cox_scores
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, MODES
from .sources import load

PLAN = "d939fd3ad4487e4c50ba334e8131608a3e158fa62be9d006a2d543e6717f2aaa"


def comparable(record):
    t, event = record.T
    return np.where((event[:, None] == 1) & (t[:, None] < t))


def ordering(x, a, record, modes=MODES, penalty=0.25):
    i, j = comparable(record)
    w = np.ones((len(i), len(x)))
    w[np.arange(len(i)), i] = 0
    w[np.arange(len(i)), j] = 0
    out = {}
    for mode in modes:
        if mode == "only":
            s = np.broadcast_to(np.log(1.4) * (1 - a) / 0.2, w.shape)
        else:
            s = cox_scores(x, a, record, w, mode, penalty)
        delta = s[np.arange(len(i)), i] - s[np.arange(len(i)), j]
        out[mode] = {
            "error": np.logaddexp(0, -delta).mean(),
            "correct": np.mean((delta > 0) + 0.5 * (delta == 0)),
        }
    return out


def comparisons(x, a, record):
    primary = ordering(x, a, record, (*MODES, "only"))
    alt = ("clinical", "fixed")
    sensitivity = {
        "lean": ordering(x[:, :3], a, record, alt),
        "light": ordering(x, a, record, alt, 0.03),
        "heavy": ordering(x, a, record, alt, 1.0),
    }
    remove = []
    for j in range(len(x)):
        keep = np.arange(len(x)) != j
        r = ordering(x[keep], a[keep], record[keep])
        remove.append(
            {k: v["error"] - r["fixed"]["error"] for k, v in r.items() if k != "fixed"}
        )
    return {
        "pairs": len(comparable(record)[0]),
        "main": primary,
        "sensitivity": sensitivity,
        "omissions": {
            k: [min(r[k] for r in remove), max(r[k] for r in remove)] for k in remove[0]
        },
    }


def test_set(x, a, record, w):
    i, j = comparable(record)
    mask = (w[:, i] == 0) & (w[:, j] == 0)
    if np.min(mask.sum(1)) == 0:
        raise ValueError("Empty test fold")
    losses = {}
    for m in MODES:
        s = cox_scores(x, a, record, w, m)
        losses[m] = (np.logaddexp(0, s[:, j] - s[:, i]) * mask).sum(1) / mask.sum(1)
    return np.array([losses[m] - losses["fixed"] for m in MODES if m != "fixed"]).T


def spread(d, a):
    n = len(a)
    w = np.random.default_rng(48899).multinomial(n, np.ones(n) / n, size=2000)
    valid = np.ones(len(w), bool)
    for r in (d.progression, d.relapse):
        i, j = comparable(r)
        valid &= (w @ r[:, 1] > 0) & ((w[:, i] == 0) & (w[:, j] == 0)).any(1)

    def run(record):
        return np.vstack(
            [test_set(d.clinical, a, record, wt) for wt in np.array_split(w[valid], 16)]
        )

    p = run(d.progression)
    r = run(d.relapse)

    def summarize(delta):
        return {
            k: {
                "positive": np.mean(v > 0),
                "spread": np.quantile(v, [0.025, 0.5, 0.975]).tolist(),
            }
            for k, v in zip(("clinical", "free", "split"), delta.T)
        }

    return {
        "n": int(valid.sum()),
        "median_test_size": float(np.median(np.sum(w[valid] == 0, axis=1))),
        "progression": summarize(p),
        "relapse": summarize(r),
        "difference": summarize(p - r),
    }


def analyze(d):
    a = d.ratios.mean(1)
    return {
        "plan": PLAN,
        "progression": comparisons(d.clinical, a, d.progression),
        "relapse": comparisons(d.clinical, a, d.relapse),
        "out_of_bag": spread(d, a),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "RISK.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    report = (
        json.dumps(clean(analyze(load(args.folder))), indent=2, allow_nan=False) + "\n"
    )
    if args.check:
        if (HERE / "risk.json").read_text() != report:
            raise SystemExit("Rate model mismatch")
        print("Risk set checks matched.")
    else:
        print(report, end="")
