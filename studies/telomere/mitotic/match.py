"""Contrast cultures that share the same source and observation dates."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations

import numpy as np
from openpyxl import load_workbook

from .evaluate import HERE, gain, m, sources

PLAN = "78ea872fb22f5b9411634c071c89663cba1503a1ee7c1ca381795c324bf7e75b"


def summarize(rows, boot=False):
    if not rows:
        return {"n": 0}
    lines = sorted({r[0] for r in rows})
    scores = {}
    for key in rows[0][3]:
        errors = defaultdict(lambda: defaultdict(list))
        for line, day, obs, preds in rows:
            e = preds[key] - obs
            errors[line][day].append([e**2, abs(e)])
        scores[key] = np.array(
            [
                np.mean([np.mean(v, axis=0) for v in errors[line].values()], axis=0)
                for line in lines
            ]
        )
    metric = {}
    draws = np.random.default_rng(6502).integers(len(lines), size=(5000, len(lines)))
    control = scores["zero"][:, 0]
    for name, values in scores.items():
        mse, mae = values.mean(0)
        metric[name] = {
            "mse": mse,
            "mae": mae,
            "wins": int((values[:, 0] < control).sum()),
            "gain": gain(control.mean(), mse),
        }
        if boot:
            g = gain(control[draws].mean(1), values[:, 0][draws].mean(1))
            metric[name]["interval"] = np.percentile(g, [2.5, 97.5]).tolist()
    return {
        "n": len(lines),
        "days": len({(row[0], row[1]) for row in rows}),
        "pairs": len(rows),
        "results": metric,
    }


def sisters(a, b, dst):
    pred, pars = m.forecast(a, b, 1)
    pred["local"] = m.local(b, 1)
    pred["observed"] = pars["molecular_rate"] * b.actual[:, 0]
    pred["observed_local"] = np.zeros(len(b.groups))
    for tr, va in b.split():
        rate = m.slope(tr.actual[:, 0], tr.actual[:, 1], tr.weights)
        pred["observed_local"][b.groups == va.groups[0]] = rate * va.actual[:, 0]
    groups = defaultdict(list)
    idx = 0
    for key, x in dst:
        for r in x[2:]:
            groups[key, *x[:2, 0], r[0]].append((idx, x[1, 2]))
            idx += 1
    changes, absolute = [], []
    for (line, _, _, day), rows in groups.items():
        for (i, yi), (j, yj) in combinations(rows, 2):
            estimates = {k: v[i] - v[j] for k, v in pred.items()}
            truth = b.actual[i, 1] - b.actual[j, 1]
            changes.append((line, day, truth, estimates))
            absolute.append(
                (
                    line,
                    day,
                    truth + yi - yj,
                    {
                        "zero": 0.0,
                        "repeat": yi - yj,
                        "observed": yi - yj + estimates["observed"],
                    },
                )
            )
    return {"change": summarize(changes, True), "level": summarize(absolute, True)}


def conditions(values, rate):
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in values:
        rows[r[0]][r[6]][r[3]].append([r[2], r[7]])
    all_cases, prospective = [], []
    for key, by in rows.items():
        shared = by.pop("parent", {})
        for a, b in combinations(by.values(), 2):
            arms = [{**shared, **v} for v in (a, b)]
            days = sorted(set(arms[0]) & set(arms[1]))
            if len(days) < 2:
                continue

            def values_at_day(arm, days=days):
                return np.array([[day, *np.mean(arm[day], axis=0)] for day in days])

            u, v = map(values_at_day, arms)

            def contrasts(start, u=u, v=v, days=days, key=key):
                dif = (u - v) - (u[start] - v[start])
                pred = {"zero": np.zeros(len(days)), "observed": rate * dif[:, 1]}
                if start:
                    p, q = [m.project(x[0], x[1], days[2:])[3] for x in (u, v)]
                    pred["saturating"] = np.r_[0.0, 0.0, rate * (p - q)]
                return [
                    (key, days[i], dif[i, 2], {k: t[i] for k, t in pred.items()})
                    for i in range(start + 1, len(days))
                ]

            all_cases.extend(contrasts(0))
            if len(days) >= 3:
                prospective.extend(contrasts(1))
    return {"all": summarize(all_cases), "later": summarize(prospective)}


def build(folder):
    if sha256((HERE / "MATCH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Protocol mismatch")
    root = sources.cache(folder)
    (src, dst, _, _), _ = sources.joined(root)
    a, b = map(m.History.make, (src, dst))
    rate = min(0, m.slope(a.actual[:, 0], a.actual[:, 1], a.weights))
    result = {"plan": PLAN, "baseline": sisters(a, b, dst)}
    wb = load_workbook(root / "moesm10.xlsx", read_only=True, data_only=True)
    try:
        for key, sheet in [("serum", "Fig1f,g,h"), ("arrest", "Fig1i,j,k")]:
            result[key] = conditions(list(wb[sheet].values)[1:], rate)
    finally:
        wb.close()
    return result


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
