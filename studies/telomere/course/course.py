"""Check the same people, annual horizons and censored timing."""

import argparse
import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_course import log_rates, project
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, MODES, diff, outcome
from .sources import load

PLAN = "7900500d9013bfc14630fd85de60e5ed1bfa99d53332770fbdf7160d986b85de"


def paired(d, month):
    a, y1 = outcome(d.progression, month)
    b, y2 = outcome(d.relapse, month)
    k = a & b
    x = d.clinical[k]
    t = d.ratios[k].mean(1)
    n = len(x)
    ys = [y1[k], y2[k]]

    def changes(v, c=None):
        def one(y):
            base = project(x, y, v, mode="clinical", counts=c)
            linked = project(x, y, v, counts=c)
            return (base - y) ** 2 - (linked - y) ** 2

        return one(ys[0]), one(ys[1])

    ca, cb = changes(t)
    delta = (ca - cb)[0]
    rng = np.random.default_rng(133)
    held = rng.integers(n, size=(10000, n))
    w = rng.multinomial(n, np.ones(n) / n, size=2000)
    mask = np.ones(len(w), bool)
    for y in ys:
        for v in (0, 1):
            mask &= (w[:, y == v] > 0).sum(1) >= 2
    ref = []
    for c in np.array_split(w[mask], 60):
        u, v = changes(t, c)
        ref.extend(((u - v) * c).sum(1) / n)
    s = x[:, 1].astype(int) * 2
    for sex in (0, 1):
        j = x[:, 1] == sex
        s[j] += x[j, 0] >= np.median(x[j, 0])
    sh = np.tile(t, (999, 1))
    for group in np.unique(s):
        sh[:, s == group] = rng.permuted(sh[:, s == group], axis=1)
    null = []
    for batch in np.array_split(sh, 30):
        u, v = changes(batch)
        null.extend((u - v).mean(1))
    return {
        "n": n,
        "conversion": ca.mean(),
        "relapse": cb.mean(),
        "contrast": delta.mean(),
        "fixed": np.quantile(delta[held].mean(1), [0.025, 0.975]).tolist(),
        "refit": np.quantile(ref, [0.025, 0.975]).tolist(),
        "valid": len(ref),
        "smaller_shuffles": np.mean(np.array(null) < delta.mean() - 1e-13),
    }


def timing(d, record):
    x = d.clinical
    t = d.ratios.mean(1)
    time, status = record.T
    n = len(t)
    i, j = np.where((status[:, None] == 1) & (time[:, None] < time))
    w = np.random.default_rng(44291).multinomial(n, np.ones(n) / n, size=10000)
    weights = w[:, i] * w[:, j]
    weights = weights[weights.sum(1) > 0]
    out = {}
    for mode in MODES:
        r = log_rates(x, t, record, np.arange(n)[:, None], mode)[:, 0]
        loss = time * np.exp(r) - status * r
        p = log_rates(x, t, record, np.column_stack((i, j)), mode)
        relative = p[:, 0] - p[:, 1]
        order = np.logaddexp(0, -relative)
        if mode == "clinical":
            base_loss = loss
            base_order = order
        delta = base_order - order
        out[mode] = {
            "nll": loss.mean(),
            "gain": diff(base_loss, loss),
            "order": order.mean(),
            "concordance": np.mean((relative > 0) + 0.5 * (relative == 0)),
            "order_gain": delta.mean(),
            "order_interval": np.quantile(
                (weights @ delta) / weights.sum(1), [0.025, 0.975]
            ).tolist(),
        }
    return {"n": n, "events": int(status.sum()), "pairs": len(i), "scores": out}


def yearly(d, record):
    rows = {}
    for year in range(3, 11):
        keep, all_y = outcome(record, year * 12)
        y = all_y[keep]
        if min(sum(y), sum(1 - y)) < 3:
            continue

        def error(m, keep=keep, y=y):
            pred = project(d.clinical[keep], y, d.ratios[keep].mean(1), mode=m)[0]
            return np.mean((y - pred) ** 2)

        err = {m: error(m) for m in MODES}
        rows[str(year)] = {
            "n": len(y),
            "fraction": y.mean(),
            "error": err,
            "gain": err["clinical"] - err["fixed"],
        }
    return {"rows": rows, "average": np.mean([r["gain"] for r in rows.values()])}


def analyze(d):
    return {
        "plan": PLAN,
        "paired": {str(month): paired(d, month) for month in (60, 120)},
        "timing": {k: timing(d, getattr(d, k)) for k in ["progression", "relapse"]},
        "yearly": {k: yearly(d, getattr(d, k)) for k in ["progression", "relapse"]},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "COURSE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    report = (
        json.dumps(clean(analyze(load(args.folder))), indent=2, allow_nan=False) + "\n"
    )
    if args.check:
        if (HERE / "course.json").read_text() != report:
            raise SystemExit("Timing and overlap mismatch")
        print("Neurological timing checks matched.")
    else:
        print(report, end="")
