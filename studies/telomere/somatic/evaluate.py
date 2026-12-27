"""Run both transport directions and publish aggregate errors only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_somatic import GRID, Transfer

from .sources import association, fetch, inventory, records, select

HERE = Path(__file__).parent
N = 1000
B = 500


def relative(z):
    out = {
        k: 100 * (1 - z["linked"] / z[k])
        for k in ["group", "history", "repeat", "drift", "proxy"]
    }
    out["proxy_over_history"] = 100 * (1 - z["proxy"] / z["history"])
    out["group_over_history"] = 100 * (1 - z["group"] / z["history"])
    out["history_over_repeat"] = 100 * (1 - z["history"] / z["repeat"])
    out["group_over_repeat"] = 100 * (1 - z["group"] / z["repeat"])
    return out


def bounds(reps):
    return {k: np.percentile([v[k] for v in reps], [2.5, 97.5]) for k in reps[0]}


def unseen(a, b, prior):
    # Match groups at the gene level even though the prior distinguishes two subgroups.
    t = Transfer(a, b, prior)
    pred = {
        k: np.empty_like(b.end)
        for k in ["linked", "history", "group", "proxy", "drift", "repeat"]
    }
    for g in np.unique(b.group):
        i = prior_group(b.group, g)
        j = ~prior_group(a.group, g)
        p, _ = Transfer(a.subset(j), b.subset(i), prior).predict()
        for k, z in p.items():
            pred[k][i] = z
    return relative(t.scores(pred))


def prior_group(groups, k):
    # The UK vocabulary is sorted. DNMT3A subgroups are adjacent at 3,4.
    return np.isin(groups, [3, 4]) if k in (3, 4) else groups == k


def compare(a, b, prior):
    t = Transfer(a, b, prior)
    base, tune = t.predict()
    errors = t.scores(base)
    raw = t.scores(base, raw=True)
    main = relative(errors)
    report = {
        "people": [t.train.n, t.target.n],
        "variants": [len(a.end), len(b.end)],
        "groups": [len(set(a.group)), len(set(b.group))],
        "gap": np.percentile(b.gap, [0, 50, 100]),
        "tuning": tune,
        "loss": errors,
        "raw_rmse_percentage_points": {k: 100 * np.sqrt(v) for k, v in raw.items()},
        "gain": main,
        "raw_gain": relative(raw),
        "balanced": relative(t.scores(base, balanced=True)),
    }
    rng = np.random.default_rng(4741)
    reps, abs_reps = [], []
    for _ in range(N):
        p, _ = t.predict(t.train.draw(rng))
        w = t.target.draw(rng)
        reps.append(relative(t.scores(p, w)))
        abs_reps.append(relative(t.scores(p, w, raw=True)))
    report["bounds"] = bounds(reps)
    report["raw_bounds"] = bounds(abs_reps)
    shuffled = []
    for _ in range(B):
        m = Transfer(a, b, rng.permutation(prior))
        p, _ = m.predict(models=["linked"])
        shuffled.append(100 * (1 - m.scores(p)["linked"] / errors["group"]))
    report["placebo"] = {
        "range": np.percentile(shuffled, [2.5, 97.5]),
        "mean": np.mean(shuffled),
        "tail": (1 + sum(v >= main["group"] - 1e-10 for v in shuffled)) / (1 + B),
    }
    report["fixed"] = {str(v): relative(t.scores(t.predict(fixed=v)[0])) for v in GRID}
    report["unseen"] = unseen(a, b, prior)
    return report


def load(folder, download=False):
    f = fetch(folder, download)
    keys, traits, covered = association(f["association"])
    if {i for i, k in enumerate(keys) if k.startswith("DNMT3A")} != {3, 4}:
        raise ValueError("Group order")
    people = [records(f[k], k == "whi") for k in ["sardinia", "whi"]]
    return keys, traits, covered, people


def run(folder, download=False):
    keys, traits, covered, people = load(folder, download)
    results = {
        "plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
        "bootstrap": N,
        "permutations": B,
        "inventory": [inventory(p) for p in people],
    }
    for rev, label in enumerate(("US", "Italy")):
        p = people[::-1] if rev else people
        a, b = [select(v, keys) for v in p]
        t = Transfer(a, b, traits["uk"])
        d = compare(a, b, traits["uk"])
        d["omit_gene"] = {}
        preds = t.predict()[0]
        genes = np.array([g.split("_")[0] for g in keys])[b.group]
        for k in np.unique(genes):
            mask = genes != k
            z = Transfer(a, b.subset(mask), traits["uk"])
            d["omit_gene"][k] = relative(
                z.scores({n: v[mask] for n, v in preds.items()})
            )
        d["sensitivity"] = {}
        for k, settings in [
            ("one", {"lo": 0.01}),
            ("half", {"lo": 0.005}),
            ("ten", {"hi": 0.1}),
            ("first", {"first": True}),
            ("depth", {"depth": True}),
            ("recount", {"recount": True}),
            ("mean", {}),
            ("measured", {}),
            ("us", {}),
            ("uk_common", {}),
        ]:
            u, v = [select(r, keys, **settings) for r in p]
            if k in ("us", "uk_common"):
                u = u.subset(covered[u.group])
                v = v.subset(covered[v.group])
            m = Transfer(u, v, traits.get(k, traits["uk"]))
            d["sensitivity"][k] = {
                "gain": relative(m.scores(m.predict()[0])),
                "test": m.target.n,
                "train": m.train.n,
            }
        print(label, d["gain"], d["bounds"]["group"], flush=True)
        results[label] = d
    return results


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 7)
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(
            clean(run(args.folder, args.download)),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    f = HERE / "results.json"
    if args.check:
        if f.read_text() != text:
            raise ValueError("Scores changed")
        print("Aggregate scores, nulls and intervals agree.")
    else:
        f.write_text(text)
