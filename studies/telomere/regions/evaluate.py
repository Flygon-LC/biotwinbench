"""Can the matching organ improve on donor-wide information?"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_regions import (
    MATE,
    PAIRS,
    SITES,
    RegionalSignal,
    contrasts,
    sources,
)
from biotwinbench.simulators.telomere_tracking import PENALTIES, ridge
from biotwinbench.simulators.tissue_telomeres import Calibration, conditional_weight
from studies.telomere.tissues.evaluate import clean
from studies.telomere.tissues.sources import LABELS, load
from studies.telomere.tissues.transfer import EXTERNAL

HERE = Path(__file__).parent
PLAN = "af216c517396b8ca23357bd8a76a0d4f441c3c48fa05c3651bbe0157f2dc86bc"


def paired(a, b, draws):
    a, b = np.asarray(a), np.asarray(b)
    boot = 100 * (1 - (draws @ a) / (draws @ b))
    omit = 100 * (1 - (a.sum() - a) / (b.sum() - b))
    return {
        "gain": 100 * (1 - a.mean() / b.mean()),
        "interval": np.percentile(boot, [2.5, 97.5]).tolist(),
        "worst": omit.min(),
        "wins": int(sum(a < b)),
    }


def summarize(people, comparisons):
    people = [p for p in people if p]
    if len(people) < 2:
        raise ValueError("Need multiple people")
    keys = list(people[0][0])
    losses = {k: np.array([np.mean([r[k] for r in p]) for p in people]) for k in keys}
    n = len(people)
    draws = np.random.default_rng(24701).multinomial(n, [1 / n] * n, size=10000)
    return {
        "people": n,
        "masks": sum(map(len, people)),
        "mse": {k: v.mean() for k, v in losses.items()},
        "gains": {
            a + "_vs_" + b: paired(losses[a], losses[b], draws) for a, b in comparisons
        },
    }


def error(x, y, weight):
    return ((y - weight * x) ** 2 + (x - weight * y) ** 2) / 2


def difference(train, test, cal, model, omit=None):
    moments = [
        [
            (x * y, (x * x + y * y) / 2)
            for a, b, x, y in contrasts(d, cal)
            if omit not in (a, b)
        ]
        for d in train
    ]
    xy, xx = np.mean([np.mean(p, axis=0) for p in moments if p], axis=0)
    weights = {
        "zero": 0,
        "regional": model.contrast,
        "fitted": xy / xx,
        "reverse": -model.contrast,
    }
    losses = []
    products = []
    for d in test:
        pairs = [(x, y) for a, b, x, y in contrasts(d, cal) if omit not in (a, b)]
        if pairs:
            products.append(np.mean([x * y for x, y in pairs]))
            losses.append(
                [{k: error(x, y, w) for k, w in weights.items()} for x, y in pairs]
            )
    if len(products) < 2:
        return None
    result = summarize(losses, [("regional", k) for k in ("zero", "fitted", "reverse")])
    signs = np.random.default_rng(24701).choice(
        [-1.0, 1.0], size=(19999, len(products))
    )
    result["tail"] = (1 + int(sum(signs @ products >= sum(products) - 1e-12))) / 20000
    result["positive"] = int(sum(v > 0 for v in products))
    result["slope"] = float(xy / xx)
    result["product"] = np.mean(products)
    return result


def masks(people, cal):
    data = defaultdict(list)
    for i, d in enumerate(people):
        for target, mate in MATE.items():
            src = sources(d, target)
            if not src:
                continue
            other = [s for s in SITES if s not in (target, mate)]
            values = {s: cal.residual(d, s) for s in src}
            row = [
                values[mate],
                *[values.get(s, 0.0) for s in other],
                *[float(s in src) for s in other],
            ]
            data[target].append(
                (i, cal.residual(d, target), row, np.array(list(values.values())[1:]))
            )
    return data


def pool(data):
    by_person = defaultdict(list)
    for records in data.values():
        for i, y, row, other in records:
            by_person[i].append(
                (y, row[0], other.mean(), (row[0] + other.sum()) / (len(other) + 1))
            )
    rows = np.array([[len(p), *r] for p in by_person.values() for r in p])
    _w, y, a, b, c = rows.T / np.sqrt(rows[:, 0])
    return c @ y / (c @ c), np.linalg.lstsq(np.c_[a, b], y, rcond=None)[0]


def candidates(train, test):
    a = np.array([r[2] for r in train])
    b = np.array([r[2] for r in test])
    y = np.array([r[1] for r in train])
    return {
        name: ridge(a[:, j:], y, b[:, j:], PENALTIES, q)
        for name, j, q in [
            ("joint", 0, False),
            ("local", 1, False),
            ("joint2", 0, True),
            ("local2", 1, True),
        ]
    }


def tune(train, folds, plates):
    loss = defaultdict(lambda: defaultdict(lambda: np.zeros(len(PENALTIES))))
    for g in range(5):
        tr = [p for p, k in zip(train, folds, strict=True) if k != g]
        te = [p for p, k in zip(train, folds, strict=True) if k == g]
        cal = Calibration.fit(tr, plates, SITES)
        a, b = masks(tr, cal), masks(te, cal)
        for target, rows in b.items():
            for k, v in candidates(a[target], rows).items():
                loss[target][k] += np.sum(
                    (v - np.array([r[1] for r in rows])[:, None]) ** 2, 0
                )
    return {t: {k: v.argmin() for k, v in d.items()} for t, d in loss.items()}


def levels(train, test, folds, cal, model, plates):
    params = tune(train, folds, plates)
    a, b = masks(train, cal), masks(test, cal)
    avg, slopes = pool(a)
    bank = defaultdict(list)
    for i, d in enumerate(test):
        for site, (group, _) in d.readings.items():
            bank[site, group].append((i, cal.residual(d, site)))
    results = [[] for _ in test]
    swaps = [[] for _ in test]
    groups = {}
    comparisons = [
        ("regional", k)
        for k in ("base", "absent", "common", "pooled", "two", "joint", "joint2")
    ] + [("joint", "local"), ("joint2", "local2")]
    for target, records in b.items():
        specific = [[] for _ in test]
        joint = candidates(a[target], records)
        for j, (i, y, row, other) in enumerate(records):
            val = row[0]
            signal = model.predict(val, other)
            pred = {
                "base": 0,
                "absent": other.sum() * conditional_weight(model.common, len(other)),
                "common": (val + other.sum())
                * conditional_weight(model.common, len(other) + 1),
                "regional": signal,
                "pooled": avg * (val + other.sum()) / (len(other) + 1),
                "two": slopes @ [val, other.mean()],
            }
            pred.update({k: v[j, params[target][k]] for k, v in joint.items()})
            losses = {k: (y - v) ** 2 for k, v in pred.items()}
            results[i].append(losses)
            specific[i].append(losses)
            s = MATE[target]
            pool_vals = [r for h, r in bank[s, test[i].readings[s][0]] if h != i]
            if pool_vals:
                wrong = np.mean([(y - model.predict(r, other)) ** 2 for r in pool_vals])
                swaps[i].append(
                    {
                        "regional": losses["regional"],
                        "wrong": wrong,
                        "absent": losses["absent"],
                    }
                )
        groups[target] = summarize(
            specific, [("regional", "common"), ("regional", "absent")]
        )
    return {
        "all": summarize(results, comparisons),
        "swap": summarize(
            swaps, [("regional", "wrong"), ("wrong", "absent"), ("regional", "absent")]
        ),
        "site": groups,
        "pooled_slope": avg,
        "pair_slopes": slopes.tolist(),
    }


def check(r, cutoff=0):
    return bool(r["gain"] >= cutoff and r["interval"][0] > 0)


def study(folder, download=False):
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    labels = {**LABELS, **EXTERNAL}
    if set(labels.values()) != set(SITES):
        raise ValueError("Unexpected site roster")
    train, folds, test = load(folder, download, labels)
    report = {"plan": PLAN, "train": len(train), "test": len(test)}
    for name, plates in [("adjusted", True), ("unadjusted", False)]:
        cal = Calibration.fit(train, plates, SITES)
        model = RegionalSignal.learn(train, cal)
        primary = difference(train, test, cal, model)
        leave = {k: difference(train, test, cal, model, k) for k in PAIRS}
        level = levels(train, test, folds, cal, model, plates)
        gains = level["all"]["gains"]
        report[name] = {
            "model": vars(model),
            "contrast_slope": model.contrast,
            "primary": primary,
            "omit": leave,
            "levels": level,
            "criteria": {
                "anatomy": bool(
                    primary
                    and check(primary["gains"]["regional_vs_zero"], 5)
                    and primary["tail"] < 0.05
                    and all(
                        d and d["gains"]["regional_vs_zero"]["gain"] > 0
                        for d in leave.values()
                    )
                    and check(gains["regional_vs_common"])
                    and check(level["swap"]["gains"]["regional_vs_wrong"])
                ),
                "better": all(
                    check(gains["regional_vs_" + k]) for k in ["joint", "joint2", "two"]
                ),
                "additional": all(
                    check(gains[k], 5)
                    for k in [
                        "regional_vs_absent",
                        "joint_vs_local",
                        "joint2_vs_local2",
                    ]
                ),
            },
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    body = (
        json.dumps(
            clean(study(args.directory, args.download)), allow_nan=False, indent=2
        )
        + "\n"
    )
    path = HERE / "results.json"
    if args.check:
        if path.read_text() != body:
            raise SystemExit("Regional results differ")
        print("Region checks match.")
    else:
        path.write_text(body)
