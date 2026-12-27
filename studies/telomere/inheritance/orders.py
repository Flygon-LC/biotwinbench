"""Transport a rank rule to a different study, keeping siblings together."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_inheritance import EndModel
from biotwinbench.simulators.telomere_order import OrderModel, standardized_ranks

from .evaluate import HERE, clean
from .rank_sources import load_pairs
from .sources import load
from .transfer import family_tables

PLAN = "cf07541b03106e634752d903f2c839ff6f617ec5c922c6001e1d9052d8954204"


def development(directory, download=False):
    training, paths = load(directory, download)
    traced = [
        (p.second, p.third)
        for p in paths
        if p.second is not None and p.third is not None
    ]
    arms = defaultdict(lambda: defaultdict(list))
    for (family, role), table in family_tables(directory, download).items():
        if family == 1:
            for a, _, y, _ in table:
                if re.fullmatch("chr[0-9]+[pq]", a):
                    arms[a][role].append(y)
    averages = [
        ((np.mean(r["Mother"]) + np.mean(r["Father"])) / 2, np.mean(r["Daughter"]))
        for r in arms.values()
        if len(r) == 3
    ]
    if (len(traced), len(averages)) != (42, 43):
        raise ValueError("Development sample changed")
    studies = [tuple(zip(*rows)) for rows in (traced, averages)]
    return (
        OrderModel.fit(studies),
        [OrderModel.fit([s]).slope for s in studies],
        EndModel.fit(training).slope,
    )


def refit(pairs, test, mode):
    """Fit on different families only. A subgroup fit preserves original weights."""
    train = [p for p in pairs if p.family != test.family]
    counts = Counter(p.family for p in train)
    xx = []
    yy = []
    weights = []
    degree = 3 if mode == "cubic" else 1
    for p in train:
        if mode in ("both", "maternal") and getattr(p, mode) != getattr(test, mode):
            continue
        x = standardized_ranks(p.parent)
        xx.append(np.vander(x, degree + 1))
        yy.append(standardized_ranks(p.target))
        weights.extend([1 / np.sqrt(counts[p.family] * len(x))] * len(x))
    w = np.array(weights)
    coeff = np.linalg.lstsq(
        np.vstack(xx) * w[:, None], np.concatenate(yy) * w, rcond=None
    )[0]
    return np.polyval(coeff, standardized_ranks(test.parent))


def recall(pred, target):
    n = len(target) // 3
    cutoff = np.sort(pred)[n - 1]
    selected = pred < cutoff
    tied = pred == cutoff
    hits = target < np.sort(target)[n]
    return (np.sum(selected & hits) + (n - selected.sum()) * np.mean(hits[tied])) / n


def forecasts(model, bp, pairs, p):
    x = standardized_ranks(p.parent)
    ordinary = model.slope * x
    return {
        "proposal": model.step(
            p.parent, parent_carrier=p.parent_carrier, child_carrier=p.child_carrier
        ),
        "zero": x * 0,
        "ordinary": ordinary,
        "old_slope": bp * x * (not p.both),
        "half": ordinary * (0.5 if p.both else 1),
        "reverse": ordinary * (p.parent_carrier or not p.child_carrier),
        "maternal_off": ordinary * (not p.maternal),
        "parent_off": ordinary * (not p.parent_carrier),
        **{
            mode: refit(pairs, p, mode)
            for mode in ("linear", "cubic", "maternal", "both")
        },
    }


def summary(v):
    return {key: np.mean([row[key] for row in v]) for key in v[0]}


def compare(family_losses):
    """Paired descriptive sensitivity with whole families as the only units."""
    out = {}
    proposal = np.array([r["proposal"] for r in family_losses])
    for mode in family_losses[0]:
        if mode == "proposal":
            continue
        ctrl = np.array([r[mode] for r in family_losses])

        def gain(ix, ctrl=ctrl):
            return 100 * (1 - proposal[ix].sum() / ctrl[ix].sum())

        resamples = [gain(list(ix)) for ix in product(range(3), repeat=3)]
        out[mode] = {
            "gain_pct": gain([0, 1, 2]),
            "per_family_pct": list(100 * (1 - proposal / ctrl)),
            "omit_pct": [gain([j for j in range(3) if i != j]) for i in range(3)],
            "resample_range_pct": [min(resamples), max(resamples)],
            "positive_of_27": sum(int(v > 1e-10) for v in resamples),
        }
    return out


def study(directory, download=False):
    if hashlib.sha256((HERE / "RANK.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    model, dev, bp = development(directory, download)
    pairs, checks = load_pairs(directory, download)
    families = (1, 2, 3)
    losses = defaultdict(list)
    retrieval = defaultdict(list)
    status = defaultdict(lambda: defaultdict(list))
    rng = np.random.default_rng(731)
    shuffled = defaultdict(list)
    for p in pairs:
        pred = forecasts(model, bp, pairs, p)
        y = standardized_ranks(p.target)
        losses[p.family].append({k: np.mean((v - y) ** 2) for k, v in pred.items()})
        retrieval[p.family].append({k: recall(v, p.target) for k, v in pred.items()})
        key = f"parent{int(p.parent_carrier)}_child{int(p.child_carrier)}"
        status[key][p.family].append(np.mean(standardized_ranks(p.parent) * y))
        random_order = rng.permuted(np.tile(pred["proposal"], (10000, 1)), axis=1)
        shuffled[p.family].append(np.mean((y - random_order) ** 2, axis=1))
    table = [summary(losses[f]) for f in families]
    score = summary(table)
    scrambled = np.mean([np.mean(shuffled[f], axis=0) for f in families], axis=0)
    swaps = [
        np.mean([row[rule] for row, rule in zip(table, choice)])
        for choice in product(("proposal", "reverse"), repeat=3)
    ]
    return {
        "plan": PLAN,
        "slope": model.slope,
        "development_slopes": dev,
        "previous_slope": bp,
        "n_pairs": len(pairs),
        "n_points": sum(len(p.target) for p in pairs),
        "figure4_adjusted_r2": checks,
        "mse": score,
        "family_mse": table,
        "comparisons": compare(table),
        "shortest_third_recall": summary([summary(retrieval[f]) for f in families]),
        "rank_correlation": {
            k: {
                "families": len(b),
                "pairs": sum(map(len, b.values())),
                "mean": np.mean([np.mean(v) for v in b.values()]),
            }
            for k, b in status.items()
        },
        "checks": {
            "role_swap_losses": swaps,
            "at_least_as_good_of_8": sum(
                int(x <= score["proposal"] + 1e-10) for x in swaps
            ),
            "scrambled_mean": np.mean(scrambled),
            "at_least_as_good_of_10000": int(
                np.sum(scrambled <= score["proposal"] + 1e-10)
            ),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    output = (
        json.dumps(
            clean(study(opts.directory, opts.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    dest = HERE / "orders.json"
    if opts.check:
        if output != dest.read_text():
            raise SystemExit("Rank checks changed")
        print("Rank checks match.")
    else:
        dest.write_text(output)
