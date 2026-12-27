"""Compare frozen and refitted estimates at successive developmental stages."""

import argparse
import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_followup import ChangeModel
from biotwinbench.simulators.telomere_infancy import Infant, slope
from studies.telomere.colonylink.evaluate import compare
from studies.telomere.recovery.evaluate import clean

from .sources import load

HERE = Path(__file__).resolve().parent
PLAN = "fcb0482d477db41da11e0ac2c67a1ec7015424fd982a1342433ae01e48ad24b8"
SEED = 28442


def line(x, y, v):
    return y.mean() + (v - x.mean()) * slope(np.column_stack((x, y)))


def local(x, y, quadratic):
    out = np.zeros_like(y)
    for j in range(len(y)):
        train = np.arange(len(y)) != j
        model = ChangeModel.fit(
            x[train],
            y[train],
            np.flatnonzero(train),
            nonlinear=quadratic,
            salt="infant/",
        )
        out[j] = model.predict(x[j : j + 1])[0]
    return out


def diagnostics(y, preds):
    def metrics(pred):
        e = pred - y
        return {
            "bias": e.mean(),
            "mse": np.mean(e**2),
            "variance": e.var(),
            "rmse_kb": np.sqrt(np.mean((np.exp(pred) - np.exp(y)) ** 2)),
            "mae_kb": np.mean(abs(np.exp(pred) - np.exp(y))),
        }

    errors = {k: (v - y) ** 2 for k, v in preds.items()}
    return {
        "n": len(y),
        "metrics": {k: metrics(v) for k, v in preds.items()},
        "against": {
            k: compare(v, errors["phase"]) for k, v in errors.items() if k != "phase"
        },
        "personal": {
            k: compare(errors["demo_" + k], errors[k]) for k in ("linear", "quadratic")
        },
    }


def shuffle(y, pred, effect):
    rng = np.random.default_rng(SEED)
    mix = rng.permuted(np.tile(effect, (999, 1)), axis=1)
    null = np.mean((pred - effect + mix - y) ** 2, axis=1)
    real = np.mean((pred - y) ** 2)
    return {
        "fraction_worse": float(np.mean(null > real + 1e-13)),
        "vs_median": 100 * (1 - real / np.median(null)),
    }


def panel(data, group, start, end, sim, other):
    demo, t = data[group]
    base = np.isfinite(t[:, start])
    valid = base & np.isfinite(t[:, end])
    x, y = t[valid, start], t[valid, end]
    history = t[base, start]
    after = start == 1 or group == "term"
    early = end == 1

    def predict(model):
        return model.predict(history, until_term=early, after_term=after)[valid[base]]

    pred = {
        "phase": predict(sim),
        "same": x,
        "full": predict(replace(sim, memory=1)),
        "average": predict(replace(sim, memory=0)),
        "slow": predict(replace(sim, early=sim.later * 0.21)),
        "granulocyte": predict(replace(sim, later=other)),
        "no_drift": predict(replace(sim, early=0, later=0)),
    }
    pred["mean"] = np.array([np.delete(y, j).mean() for j in range(len(y))])
    pred["gap"] = x + np.array([np.delete(y - x, j).mean() for j in range(len(y))])
    pred["ols"] = np.array(
        [line(np.delete(x, j), np.delete(y, j), v) for j, v in enumerate(x)]
    )
    z = np.column_stack((demo[valid], x))
    for k, q in [("linear", False), ("quadratic", True)]:
        pred[k] = local(z, y, q)
        pred["demo_" + k] = local(z[:, :-1], y, q)
        pred["corrected_" + k] = pred["phase"] + local(z, y - pred["phase"], q)
    if group == "preterm" and end == 2:
        g = data["term"][1][:, [0, 2]]
        a, b = g[np.isfinite(g).all(1)].T
        pred["term_ols"] = line(a, b, x)
        if not after:
            pred["term_ols_phase"] = line(a, b, x + sim.early)
    out = diagnostics(y, pred)
    out["baseline_n"] = int(base.sum())
    out["shuffle"] = shuffle(y, pred["phase"], sim.memory * x)
    return out


def third(data, sim):
    z, t = data["preterm"]
    valid = np.isfinite(t).all(1)
    x, v, y = t[valid].T
    current = np.isfinite(t[:, 1])
    both = np.isfinite(t[:, :2]).all(1)
    pred = {
        "phase": sim.predict(t[both, :2], after_term=True)[valid[both]],
        "second": sim.predict(t[current, 1], after_term=True)[valid[current]],
        "second_same_group": sim.predict(t[both, 1], after_term=True)[valid[both]],
        "unadjusted": replace(sim, early=0).predict(t[both, :2], after_term=True)[
            valid[both]
        ],
        "arithmetic": np.logaddexp(x, v) - np.log(2),
        "geometric": (x + v) / 2,
        "same": v,
    }
    design = np.column_stack((z[valid], v, x))
    for k, q in [("linear", False), ("quadratic", True)]:
        pred[k] = local(design, y, q)
        pred["demo_" + k] = local(design[:, :-1], y, q)
    out = diagnostics(y, pred)
    out["baseline_n"] = int(both.sum())
    out["shuffle_birth"] = shuffle(y, pred["phase"], sim.memory * x * 0.5)
    return out


def analyze(data, steps, dev, blocks):
    sim = Infant(*steps[:2], slope(dev))
    results = {}
    for name, group, i, j, n in [
        ("preterm_year", "preterm", 0, 2, 18),
        ("preterm_early", "preterm", 0, 1, 20),
        ("preterm_late", "preterm", 1, 2, 25),
        ("term", "term", 0, 2, 30),
    ]:
        p = panel(data, group, i, j, sim, steps[2])
        if p["n"] != n:
            raise ValueError(f"Check inventory for {name}, observed {p['n']}")
        results[name] = p
    extra = third(data, sim)
    if extra["n"] != 16:
        raise ValueError("Three-visit count")

    def positive(e):
        return e["interval"][0] > 0

    def match(p):
        return (
            positive(p["against"]["average"])
            and p["metrics"]["phase"]["variance"] < p["metrics"]["average"]["variance"]
            and p["shuffle"]["fraction_worse"] >= 0.95
        )

    prim = [results[k] for k in ["preterm_year", "preterm_early"]]
    early = all(
        positive(p["against"]["slow"]) and p["against"]["slow"]["gain"] >= 5
        for p in prim
    )
    personal = all(match(p) for p in prim)
    superior = all(
        all(
            positive(p["against"][k])
            for k in [
                "ols",
                "linear",
                "quadratic",
                "corrected_linear",
                "corrected_quadratic",
            ]
        )
        for p in prim
    )
    benefit = positive(extra["against"]["second"]) and all(
        positive(e) for e in extra["personal"].values()
    )
    return {
        "plan": PLAN,
        "development": len(dev),
        "n_blocks": len(set(blocks)),
        "steps": steps.tolist(),
        "memory": sim.memory,
        "results": results,
        "third": extra,
        "early": bool(early),
        "personal": bool(personal),
        "superior": bool(superior and personal and early),
        "extra": bool(benefit),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Study plan changed")
    report = analyze(*load(args.folder, args.download))
    text = json.dumps(clean(report), indent=2, allow_nan=False) + "\n"
    if args.check:
        if (HERE / "results.json").read_text() != text:
            raise SystemExit("Early forecast mismatch")
        print("Infancy forecasts matched.")
    else:
        print(text, end="")
