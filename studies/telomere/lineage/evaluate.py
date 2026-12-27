"""Assess cross-study transfer of a lineage covariance and nuisance models."""

import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np

from biotwinbench.simulators.telomere_lineage import (
    MODELS,
    choices,
    loss,
    permutation_losses,
)
from studies.telomere.recovery.evaluate import clean

from .sources import HERE, load

PLAN = "68361d25d59b1ebd6b84a059e032a18ace6093b0defdf7355af63f247906ee28"


def pool(grouped):
    return np.array([np.mean(v, axis=0) for v in grouped.values()])


def tune(groups):
    selected = {}
    for mode in MODELS:
        grid = choices(mode)
        errors = defaultdict(list)
        for g in groups:
            errors[g.donor].append([loss(g, item) for item in grid])
        selected[mode] = grid[np.argmin(pool(errors).mean(0))]
    return selected


def reductions(x, y):
    return 100 * (1 - x / y)


def assess(groups, models, variant="primary"):
    errors = defaultdict(list)
    n = 0
    for g in groups:
        mask = np.ones(len(g.y) - g.earlier, bool)
        if variant == "large" and len(g.y) < 12:
            continue
        if variant == "close":
            k = g.mutation.copy()
            np.fill_diagonal(k, 0)
            mask = k.max(1) >= 0.5
        if not mask.any():
            continue
        n += int(mask.sum())
        errors[g.donor].append(
            [loss(g, m, mask, variant == "clip") for m in models.values()]
        )
    if not errors:
        return None
    values = pool(errors)
    means = values.mean(0)
    rng = np.random.default_rng(474786)
    count = len(errors)
    sampled = values[rng.integers(count, size=(5000, count))].mean(1)
    omit = values.sum(0) - values
    summary = {}
    for j, key in enumerate(models):
        if key == "linked":
            continue
        delta = reductions(sampled[:, -1], sampled[:, j])
        stats = {
            "gain": reductions(means[-1], means[j]),
            "donors": int((values[:, -1] < values[:, j] - 1e-12).sum()),
        }
        if count >= 2:
            drops = reductions(omit[:, -1], omit[:, j])
            stats.update(
                interval=np.quantile(delta, [0.025, 0.975]).tolist(),
                omit=[min(drops), max(drops)],
            )
        summary[key] = stats
    return {
        "donors": count,
        "groups": sum(map(len, errors.values())),
        "targets": n,
        "mse": dict(zip(models, means)),
        "linked_vs": summary,
    }


def shuffled(groups, setting):
    rng = np.random.default_rng(7458)
    errors = defaultdict(list)
    for g in groups:
        order = np.vstack(
            [
                np.arange(len(g.y)),
                rng.permuted(np.tile(np.arange(len(g.y)), (499, 1)), axis=1),
            ]
        )
        values = permutation_losses(g, setting, order)
        np.testing.assert_allclose(values[0], loss(g, setting), atol=1e-10)
        errors[g.donor].append(values)
    z = pool(errors).mean(0)
    return {
        "worse": int(np.sum(z[1:] > z[0] + 1e-12)),
        "median_advantage": reductions(z[0], np.median(z[1:])),
    }


def study(groups, models):
    r = {
        key: assess(groups, models, key)
        for key in ("primary", "large", "close", "clip")
    }
    r["from_other_study"] = {k: list(v[1:]) for k, v in models.items()}
    r["shuffle"] = shuffled(groups, models["linked"])
    return r


def analyze(folder, download=False):
    stem, cml, late = load(folder, download)
    a, b = tune(stem), tune(cml)
    results = {"stem": study(stem, b), "cml": study(cml, a)}

    def passed(keys):
        return all(
            v["primary"]["linked_vs"][m]["interval"][0] > 0
            and v["primary"]["linked_vs"][m]["omit"][0] > 0
            and v["shuffle"]["worse"] >= 475
            for v in results.values()
            for m in keys
        )

    gain = passed(("mean", "nuisance", "similarity"))
    return dict(
        plan=PLAN,
        **results,
        later=assess(late, a),
        gain=gain,
        specific=gain and passed(("nearest", "topology")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    s = (
        json.dumps(
            clean(analyze(args.folder, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    if args.check:
        if s != (HERE / "results.json").read_text():
            raise SystemExit("Replay mismatch")
        print("Lineage checks matched.")
    else:
        print(s, end="")
