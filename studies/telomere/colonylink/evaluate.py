"""Unranked within-donor comparisons on two external colony panels."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_colony as sim
from studies.telomere.recovery.evaluate import clean

from .sources import FOCAL, LABELS, groups, load

HERE = Path(__file__).resolve().parent
PLAN = "1052e952772678448c677e95821fe1afa47ea09173b9caf033de0d9ee19317d9"
STUDIES = ["CML", "lymphocytes"]
SEED = 49075


def compare(base, new):
    def gain(a, b):
        return 100 * (1 - b / a)

    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(base), size=(10000, len(base)))
    return {
        "gain": gain(base.mean(), new.mean()),
        "interval": np.quantile(
            gain(base[idx].mean(1), new[idx].mean(1)), [0.025, 0.975]
        ).tolist(),
        "worst_delete": gain(base.sum() - base, new.sum() - new).min(),
        "wins": int((new < base).sum()),
    }


def scramble(train, held, reps=999):
    rng = np.random.default_rng(SEED)
    w, _ = sim.fit(train, "linked")
    v, _ = sim.fit(train, "total", target=2)

    def donor(g):
        loss = []
        for block in g:
            z = sim.expand(block)
            e = z @ w
            resid = -z @ v
            mix = np.argsort(rng.random((reps, len(z))), axis=1)
            pred = e + w[2] * (resid[mix] - resid)
            loss.append(2 * pred.var(axis=1, ddof=1))
        return np.mean(loss, axis=0)

    null = np.mean([donor(g) for g in held], axis=0)
    true = np.mean(w @ sim.donors(held) @ w)
    return {
        "fraction_worse": float((null > true + 1e-14).mean()),
        "null_median": np.median(null),
        "observed": true,
    }


def outcome(losses):
    pairs = [
        ("total", "linked"),
        ("total", "free"),
        ("depth", "total"),
        ("zero", "linked"),
        ("flex", "linked"),
        ("free", "linked"),
        ("flex_all", "linked"),
        ("flex", "flex_all"),
    ]
    out = {
        f"{new}_vs_{base}": compare(losses[base], losses[new]) for base, new in pairs
    }
    out["rmse"] = {k: np.sqrt(v.mean()) for k, v in losses.items()}
    return out


def direction(train, held):
    test = sim.donors(held)
    result = outcome({name: sim.score(train, test, name) for name in sim.MODELS})
    result["within"] = outcome({name: sim.within(test, name) for name in sim.MODELS})
    result["specificity"] = scramble(train, held)
    result["fits"] = {}
    for name in ["total", "linked", "free"]:
        w, p = sim.fit(train, name)
        result["fits"][name] = {"penalty": p, "weights": w[:3].tolist()}
    gains = []
    for i in range(len(train)):
        sub = np.delete(train, i, 0)
        gains.append(
            100
            * (
                1
                - sim.score(sub, test, "linked").mean()
                / sim.score(sub, test, "total").mean()
            )
        )
    result["worst_remove_training"] = min(gains)
    return result


def substitutions(raw):
    vals = {}
    for i, lab in enumerate(LABELS):
        panel = sim.donors(groups(raw, "lymphocytes", context=i))
        vals[lab] = sim.within(panel, "free").mean()
    return {
        "rank": 1 + sum(bool(v < vals[LABELS[FOCAL]]) for v in vals.values()),
        "mse": vals,
    }


def study(raw, inventory):
    primary = {s: groups(raw, s) for s in STUDIES}
    out = {"plan": PLAN, "inventory": inventory, "specificity": substitutions(raw)}
    signal = out["specificity"]["rank"] <= 3
    model = True
    stable = True
    for j, study in enumerate(STUDIES):
        other = STUDIES[1 - j]
        results = direction(sim.donors(primary[other]), primary[study])
        results["test"] = {
            "people": len(primary[study]),
            "groups": sum(len(p) for p in primary[study]),
            "colonies": sum(len(g) for p in primary[study] for g in p),
        }
        d = results["linked_vs_total"]
        signal = (
            signal
            and d["gain"] >= 5
            and d["interval"][0] > 0
            and d["worst_delete"] > 0
            and results["worst_remove_training"] > 0
            and results["linked_vs_flex"]["gain"] > 0
            and results["within"]["linked_vs_total"]["gain"] > 0
            and results["specificity"]["fraction_worse"] >= 0.95
        )
        model = model and all(
            results["linked_vs_" + other_model]["interval"][0] > 0
            for other_model in ["free", "flex_all"]
        )
        results["sensitivity"] = {}
        for mode in ["clipped", "raw", "matched", "no_state", "pooled"]:
            train = sim.donors(groups(raw, other, mode))
            test = sim.donors(groups(raw, study, mode))
            score = compare(
                sim.score(train, test, "total"), sim.score(train, test, "linked")
            )
            score.update(train_people=len(train), test_people=len(test))
            results["sensitivity"][mode] = score
            if mode in ["clipped", "raw"] and score["gain"] * d["gain"] < 0:
                stable = False
        out[study] = results
    out.update(
        stable=bool(stable), signal=bool(signal), superior=bool(signal and model)
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    values = study(*load(a.folder, a.download))
    text = json.dumps(clean(values), allow_nan=False, indent=2) + "\n"
    if a.check:
        if text != (HERE / "results.json").read_text():
            raise SystemExit("Colony comparison mismatch")
        print("Colony comparison matched.")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
