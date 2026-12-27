"""Transfer one latent donor state to nine previously unscored tissues."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_regions import (
    SITES,
    RegionalSignal,
    infer,
    loadings,
    reserve_sources,
)
from biotwinbench.simulators.telomere_tracking import PENALTIES, ridge
from biotwinbench.simulators.tissue_telomeres import (
    Calibration,
    Donor,
)
from biotwinbench.simulators.tissue_telomeres import features as demographic
from studies.telomere.tissues.evaluate import clean
from studies.telomere.tissues.sources import LABELS, load
from studies.telomere.tissues.transfer import EXTERNAL

from .evaluate import HERE, check, summarize

PLAN = "f319ffa2b655c89bc5c0af6bb52bed0a84446e5180658f9969c83ed1ae17e0f9"
AMENDMENT = "7eb376fb18d002c3a0148dd310d0a3439c51fa751d4dc91d69e8d8d8e8b81a9d"
RESERVED = {
    "Testis": "testis",
    "Ovary": "ovary",
    "Vagina": "vagina",
    "Prostate": "prostate",
    "Breast - Mammary Tissue": "breast",
    "Muscle - Skeletal": "muscle",
    "Artery - Coronary": "coronary",
    "Artery - Aorta": "aorta",
    "Brain - Cortex": "cortex",
}
TARGETS = tuple(RESERVED.values())


def restrict(ds, sites):
    return [
        Donor(
            d.decade,
            d.sex,
            d.hardy,
            {s: v for s, v in d.readings.items() if s in sites},
        )
        for d in ds
    ]


def target_fit(train, k, plates):
    ds = [d for d in train if k in d.readings]
    idx = sorted({d.readings[k][0] for d in ds}) if plates else []
    x = np.array(
        [[*demographic(d), *[float(d.readings[k][0] == g) for g in idx]] for d in ds]
    )
    width = x.shape[1] - len(idx)
    y = np.array([d.readings[k][1] for d in ds])
    b = np.linalg.solve(
        x.T @ x + np.diag([0.0] + [1.0] * (width - 1) + [10.0] * len(idx)), x.T @ y
    )
    scale = np.std(y - x @ b)
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("No target variation")
    return Calibration(
        {k: b[:width]}, dict(zip(idx, b[width:], strict=True)), {k: scale}
    )


def calibrate(train, plates):
    src = restrict(train, SITES)
    c = Calibration.fit(src, plates, SITES)
    return {
        **dict.fromkeys(SITES, c),
        **{t: target_fit(train, t, plates) for t in TARGETS},
    }


def features(ds, cal):
    out = defaultdict(list)
    for i, d in enumerate(ds):
        for k in TARGETS:
            if k in d.readings and (src := reserve_sources(d, k)):
                y = cal[k].residual(d, k)
                vals = {s: cal[s].residual(d, s) for s in src}
                v = np.array(list(vals.values()))
                design = [
                    *[float(s in vals) for s in SITES],
                    *[vals.get(s, 0.0) for s in SITES],
                ]
                out[k].append(
                    (
                        i,
                        y,
                        design,
                        src,
                        v,
                        [v.mean(), np.median(v), np.clip(v, -2, 2).mean()],
                    )
                )
    return out


def fits(a, b):
    train = np.array([r[2] for r in a])
    test = np.array([r[2] for r in b])
    y = np.array([r[1] for r in a])
    return {
        k: ridge(train[:, :j], y, test[:, :j], PENALTIES, q)
        for k, j, q in [
            ("flags", len(SITES), False),
            ("linear", None, False),
            ("quadratic", None, True),
        ]
    }


def tune(ds, folds, plates):
    loss = defaultdict(lambda: defaultdict(lambda: np.zeros(len(PENALTIES))))
    for g in range(5):
        tr = [p for p, k in zip(ds, folds, strict=True) if g != k]
        te = [p for p, k in zip(ds, folds, strict=True) if g == k]
        cal = calibrate(tr, plates)
        a, b = features(tr, cal), features(te, cal)
        for k, rows in b.items():
            for name, v in fits(a[k], rows).items():
                loss[k][name] += (
                    (v - np.array([r[1] for r in rows])[:, None]) ** 2
                ).sum(0)
    return {
        k: {name: v.argmin() for name, v in scores.items()}
        for k, scores in loss.items()
    }


def pooled(records):
    count = Counter(r[0] for r in records)
    w = np.array([1 / np.sqrt(count[r[0]]) for r in records])
    y = np.array([r[1] for r in records]) * w
    x = np.array([r[-1] for r in records]) * w[:, None]
    return x[:, 0] @ y / (x[:, 0] @ x[:, 0]), np.linalg.lstsq(x, y, rcond=None)[0]


def gap(rows):
    contrasts = []
    for d in rows:
        if "testis" in d and len(d) > 1:
            others = [r for k, r in d.items() if k != "testis"]
            contrasts.append(
                [
                    d["testis"]["model"],
                    d["testis"]["base"],
                    *[np.mean([r[k] for r in others]) for k in ("model", "base")],
                ]
            )
    n = len(contrasts)
    weights = np.random.default_rng(24701).multinomial(n, [1 / n] * n, size=10000)

    def delta(a, b, c, d):
        return 100 * (a / b - c / d)

    return {
        "people": n,
        "others_minus_testis": delta(*np.sum(contrasts, 0)),
        "interval": np.percentile(
            delta(*(weights @ contrasts).T), [2.5, 97.5]
        ).tolist(),
    }


def run(train, test, folds, plates):
    cal = calibrate(train, plates)
    rho = RegionalSignal.learn(restrict(train, SITES), cal[SITES[0]]).common
    w = loadings(train, cal, rho)
    a, b = features(train, cal), features(test, cal)
    pars = tune(train, folds, plates)
    single, robust = pooled([r for rows in a.values() for r in rows])
    bank = defaultdict(list)
    for i, d in enumerate(test):
        for s in SITES:
            if s in d.readings:
                bank[s, d.readings[s][0]].append((i, cal[s].residual(d, s)))
    rows = [{} for d in test]
    swaps = [[] for d in test]
    rng = np.random.default_rng(1471)
    for k in TARGETS:
        local, _ = pooled(a[k])
        pred = fits(a[k], b[k])
        for j, (i, y, _, src, v, means) in enumerate(b[k]):
            weights = np.array([w[s] for s in src])
            equal = np.full(len(src), np.sqrt(rho))
            p = {
                "base": 0.0,
                "model": w[k] * infer(v, weights),
                "gaussian": w[k] * infer(v, weights, False),
                "equal": np.sqrt(rho) * infer(v, equal),
                "common": np.sqrt(rho) * infer(v, equal, False),
                "slope": single * means[0],
                "pooled": robust @ means,
                "local": local * means[0],
            }
            p.update({name: t[j, pars[k][name]] for name, t in pred.items()})
            rows[i][k] = {name: (y - value) ** 2 for name, value in p.items()}
            others = [
                [u for h, u in bank[s, test[i].readings[s][0]] if h != i] for s in src
            ]
            if all(others):
                x = np.stack([rng.choice(r, size=256) for r in others], axis=1)
                swaps[i].append(
                    {
                        "model": rows[i][k]["model"],
                        "base": y * y,
                        "wrong": np.mean((y - w[k] * infer(x, weights)) ** 2),
                    }
                )
    pairs = [
        ("model", k)
        for k in (
            "base",
            "gaussian",
            "equal",
            "common",
            "slope",
            "pooled",
            "local",
            "flags",
            "linear",
            "quadratic",
        )
    ] + [("linear", "flags"), ("quadratic", "flags")]
    all_scores = summarize([list(d.values()) for d in rows], pairs)
    sites = {k: summarize([[d[k]] for d in rows if k in d], pairs) for k in TARGETS}
    remove = {
        k: summarize(
            [[v for t, v in d.items() if t != k] for d in rows], [("model", "base")]
        )["gains"]["model_vs_base"]
        for k in TARGETS
    }
    swapped = summarize(
        swaps, [("model", "wrong"), ("model", "base"), ("wrong", "base")]
    )
    gain = all_scores["gains"]
    useful = bool(
        check(gain["model_vs_base"], 5)
        and check(gain["model_vs_flags"])
        and check(swapped["gains"]["model_vs_wrong"])
        and sum(v["gains"]["model_vs_base"]["gain"] > 0 for v in sites.values()) >= 6
    )
    return {
        "rho": rho,
        "weights": w,
        "train_masks": {k: len(v) for k, v in a.items()},
        "overall": all_scores,
        "swap": swapped,
        "sites": sites,
        "leave_out": remove,
        "gap": gap(rows),
        "criteria": {
            "useful": useful,
            "advantage": useful
            and all(
                check(gain["model_vs_" + k])
                for k in ("slope", "pooled", "local", "linear", "quadratic")
            ),
            "loadings": check(gain["model_vs_equal"]),
            "tails": check(gain["model_vs_gaussian"]),
        },
    }


def study(folder):
    if hashlib.sha256((HERE / "RESERVE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    if hashlib.sha256((HERE / "CALIBRATION.md").read_bytes()).hexdigest() != AMENDMENT:
        raise ValueError("Changed calibration")
    train, folds, test = load(folder, labels={**LABELS, **EXTERNAL, **RESERVED})
    return {
        "plan": PLAN,
        "amendment": AMENDMENT,
        "train": len(train),
        "test": len(test),
        **{
            k: run(train, test, folds, p)
            for k, p in (("adjusted", True), ("unadjusted", False))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    body = json.dumps(clean(study(args.directory)), allow_nan=False, indent=2) + "\n"
    path = HERE / "reserve.json"
    if args.check:
        if body != path.read_text():
            raise SystemExit("Reserve results differ")
        print("Reserve checks match.")
    else:
        path.write_text(body)
