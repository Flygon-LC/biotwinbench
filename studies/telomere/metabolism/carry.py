"""Does a forecast advantage require changes after baseline?"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_metabolism import Forecaster, prepare, separate
from studies.telomere.inheritance.evaluate import clean

from .evaluate import LINKS, comparison
from .sources import HERE, samples
from .stanford import stanford

PLAN = "81691d90980549616c680cef1e3c6bfc90bc7fca29aaf2acac92065b2fe3473c"


def resample(n):
    return (
        np.random.default_rng(292).multinomial(n, np.ones(n) / n, 10000).astype(float)
    )


def breakdown(initial, later, base, link, w):
    den = (later - base) ** 2
    out = {}
    for k, num in separate(initial, later, base, link).items():
        out[k] = {
            "points": 100 * (num.sum(0) / den.sum(0)).mean(),
            "range": np.percentile(
                100 * ((w @ num) / (w @ den)).mean(1), [2.5, 97.5]
            ).tolist(),
        }
    return out


def primary(src, present, xy, group):
    z, y = prepare(*xy, True)
    ids = [j for j, _, _ in group]

    def pred(model, linked):
        return np.column_stack(
            [model.model(j, a if linked else ()).project(z) for j, _, a in group]
        )

    w = resample(len(z))
    future = pred(src, True)
    now = pred(present, True)
    return {
        "parts": breakdown(z[:, ids], y[:, ids], pred(src, False), future, w),
        "vs_static": comparison((future - y[:, ids]) ** 2, (now - y[:, ids]) ** 2, w),
    }


def external(models, x, y):
    # Only three columns are present. Indices 1 to 3 are the matching source channels.
    z = (x - x.mean(0)) / x.std(0)
    later = (y - x.mean(0)) / x.std(0)
    design = np.column_stack([np.zeros(len(x)), z])
    baseline = z[:, 1:]
    future = later[:, 1:]
    w = resample(len(x))
    out = {}
    for mode in ["hidden", "full"]:
        src = models[mode]
        hidden = mode == "hidden"
        truth = future if hidden else future - baseline

        def pred(model, method, hidden=hidden):
            columns = []
            for j in (2, 3):
                cols = () if hidden else (j,)
                if method in ("link", "all"):
                    cols += (5 - j,)
                if method in ("alternative", "all"):
                    cols += (1,)
                if cols:
                    columns.append(model.model(j, cols).project(design))
                else:
                    columns.append(np.full(len(x), model.outcomes[:, j].mean()))
            return np.column_stack(columns)

        predicted = {k: pred(src, k) for k in ["base", "link", "alternative", "all"]}
        loss = {k: (v - truth) ** 2 for k, v in predicted.items()}
        # A linear partner effect is additive. Substitute each other person and
        # average losses, keeping the correct target and any own input fixed.
        effects = np.column_stack(
            [
                src.model(j, (5 - j,) if hidden else (j, 5 - j)).project(design)
                - src.model(j, (5 - j,) if hidden else (j, 5 - j)).project(
                    design * (np.arange(4) != 5 - j)
                )
                for j in (2, 3)
            ]
        )
        errors = (predicted["link"] - effects - truth)[:, None, :] + effects[None, :, :]
        loss["wrong"] = (errors**2).sum(1) / (len(x) - 1) - loss["link"] / (len(x) - 1)
        if hidden:
            loss["static"] = (pred(models["static"], "link") - truth) ** 2
        else:
            loss["retain"] = truth**2
        out[mode] = {
            k: comparison(loss["link"], v, w) for k, v in loss.items() if k != "link"
        }
        if hidden:
            out["parts"] = breakdown(
                baseline, future, predicted["base"], predicted["link"], w
            )
    return out


def study(path, download):
    if sha256((HERE / "CARRY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed follow-up")
    train, tests = samples(path, download)
    x, y = train
    src = Forecaster(x, y, True)
    present = Forecaster(x, x[:, :6], True)
    prior = {
        label: {
            k: primary(src, present, p, LINKS[k])
            for k in ("telomere", "lipids", "pressure")
        }
        for label, p in tests.items()
    }
    models = {
        "full": Forecaster(x, y, False, False),
        "hidden": Forecaster(x, y, True, False),
        "static": Forecaster(x, x[:, :6], True, False),
    }
    reduced = {
        label: external(models, a[:, 1:4], b[:, 1:4]) for label, (a, b) in tests.items()
    }
    t = stanford(path, download)
    for k in (1, 2, 3):
        reduced["Stanford" + str(k + 1)] = external(models, t[0], t[k])
    return {
        "plan": PLAN,
        "original": prior,
        "reduced": reduced,
        "masked": all(
            all(
                r["hidden"][k]["range"][0] > 0 for k in ["base", "alternative", "wrong"]
            )
            for r in reduced.values()
        ),
        "full": all(
            r["full"]["base"]["gain"] >= 5
            and min(r["full"][k]["range"][0] for k in ["base", "retain"]) > 0
            for r in reduced.values()
        ),
        "dynamic": all(
            min(r["parts"]["change"]["range"][0], r["hidden"]["static"]["range"][0]) > 0
            for r in reduced.values()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(
            clean(study(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "carry.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Decomposition changed")
        print("Forecast decomposition matches.")
    else:
        path.write_text(text)
