"""Run the glycemic clock and direct telomere tests without test-person fitting."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_glycemia import forecasts
from biotwinbench.simulators.telomere_metabolism import Forecaster, prepare
from studies.telomere.metabolism.evaluate import clean, group
from studies.telomere.metabolism.sources import BOOK, samples

from .sources import nhanes, stanford, ukraine

PLAN = "533f2e57d78fe9269e700a2c6c4f16cc85a9e4552563829fcc26e7a0948f7664"
HERE = Path(__file__).parent


def test(source, target, j, second=False):
    y = target[:, 6 + j] - target[:, j]
    pred = forecasts(
        source[:, :6], source[:, 6 + j] - source[:, j], target[:, :6], j, second
    )
    err = {k: (v.reshape(len(y), -1) - y[:, None]) for k, v in pred.items()}
    loss = {k: (d * d).mean(1) for k, d in err.items()}
    n = len(y)
    draws = np.random.default_rng(342).multinomial(n, np.full(n, 1 / n), 10000)

    def comparison(k, base):
        a, b = loss[k], loss[base]
        return {
            "gain": 100 * (1 - a.mean() / b.mean()),
            "range": np.quantile(
                100 * (1 - (draws @ a) / (draws @ b)), [0.025, 0.975]
            ).tolist(),
            "delete_min": 100 * (1 - ((a.sum() - a) / (b.sum() - b)).max()),
            "variance_gain": 100 * (1 - err[k].var() / err[base].var()),
        }

    stats = {
        k: comparison("link", k)
        for k in ("retain", "average", "own", "tg", "ratio", "wrong", "all", "duration")
    }
    quad = comparison("link2", "own2")
    own = stats["own"]
    good = (
        own["gain"] >= 5
        and min(
            own["range"][0],
            own["delete_min"],
            own["variance_gain"],
            quad["gain"],
            *(stats[k]["gain"] for k in ("retain", "average", "tg", "ratio", "wrong")),
        )
        > 0
    )
    out = {
        "n": n,
        "days": np.percentile(target[:, 4], [0, 50, 100]).tolist(),
        "rmse": {k: np.sqrt(v.mean()) for k, v in loss.items()},
        "link": stats,
        "quad": quad,
        "pass": good,
    }
    if not j:
        comp = {
            k: comparison("triangular", k)
            for k in ["own", "retain", "link", "uniform", "all", "duration"]
        }
        out.update(
            response=comp,
            clock_pass=all(r["gain"] >= 5 and r["range"][0] > 0 for r in comp.values()),
        )
    return out


def run(path, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Study plan changed")
    train, us = nhanes(path, download)
    tel, panels = samples(path, download)
    groups = {
        "Phase2": us,
        "Stanford": stanford(path, download),
        "Ukraine": ukraine(path / BOOK, panels["Ukraine"]),
        "Younger": us[us[:, 8] < 60],
        "Older": us[us[:, 8] >= 60],
        "Fasting": us[us[:, 9] > 0],
    }
    names = ["A1C", "Glucose"]
    out = {
        name: {label: test(train, t, j) for label, t in groups.items()}
        for j, name in enumerate(names)
    }
    subset = lambda a: a[np.isfinite(a[:, 5])]
    out["serum"] = test(subset(train), subset(us), 1, True)
    src = Forecaster(*tel, False)
    direct = {}
    for label, p in panels.items():
        z, y = prepare(*p, False)
        n = len(y)
        w = np.random.default_rng(342).multinomial(n, np.full(n, 1 / n), 10000)
        direct[label] = {
            k: group(src, z, y, [(j, (), (1 - j,))], w)["vs"]
            for j, k in enumerate(["telomere", "A1C"])
        }
    gates = {
        key: all(
            p[key][fit]["gain"] >= 5 and p[key][fit]["range"][0] > 0
            for p in direct.values()
            for fit in ("base", "base2")
        )
        for key in ["telomere", "A1C"]
    }
    for label, cohorts in [
        ("external", ["Phase2", "Stanford"]),
        ("including_intervention", ["Phase2", "Stanford", "Ukraine"]),
    ]:
        gates[label] = {k: all(out[k][c]["pass"] for c in cohorts) for k in names}
        gates[label]["clock"] = all(out["A1C"][c]["clock_pass"] for c in cohorts)
    return {
        "plan": PLAN,
        "train": len(train),
        "serum_train": len(subset(train)),
        "passes": gates,
        "direct": direct,
        **out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "results.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Results changed")
        print("Glycemic and telomere forecasts reproduced.")
    else:
        path.write_text(text)
