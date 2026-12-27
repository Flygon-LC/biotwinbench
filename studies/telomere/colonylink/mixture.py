"""Hold the training and evaluation samples fixed while separating cell groups."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_colony as sim
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, STUDIES, compare
from .sources import blocks_by_label, load


def nested(raw, study, threshold):
    outer = defaultdict(dict)
    for key, x in blocks_by_label(raw, study).items():
        if len(x) >= threshold:
            outer[key[:-1]][key[-1]] = np.log(np.array(x))
    people = defaultdict(list)
    for key, cluster in outer.items():
        if sum(len(x) for x in cluster.values()) >= 3:
            people[key[0]].append(cluster)
    return list(people.values())


def parts(cluster):
    sizes = np.array([len(x) for x in cluster.values()])
    all_rows = np.vstack(list(cluster.values()))
    n = len(all_rows)
    total = sim.pair_moment(all_rows)
    w = np.zeros_like(total)
    same = np.zeros_like(total)
    for x in cluster.values():
        if len(x) > 1:
            term = (len(x) - 1) * sim.pair_moment(x) / (n - 1)
            w += term
            same += len(x) * term / n
    same_fraction = (sizes @ (sizes - 1)) / (n * (n - 1))
    return total, w, total - w, same, total - same, same_fraction


def split(people):
    sums = []
    for groups in people:
        by_group = [parts(cluster) for cluster in groups]
        sums.append([np.mean(m, 0) for m in zip(*by_group, strict=True)])
    return [np.stack(x) for x in zip(*sums, strict=True)]


def label_moments(people, mode):
    labels = sorted({s for g in people for block in g for s in block})
    basis = dict(zip(labels, np.eye(len(labels)), strict=True))

    def gram(block):
        def features(s, x):
            code = np.tile(basis[s], (len(x), 1))
            cols = [code]
            if mode != "labels":
                cols.append(x[:, :2] if mode == "basic" else x[:, :3])
            if mode == "interactions":
                cols.extend(code * x[:, i : i + 1] for i in range(3))
            return np.column_stack([*cols, x[:, 3]])

        f = np.vstack([features(s, x) for s, x in block.items()])
        centered = f - f.mean(0)
        return 2 * centered.T @ centered / (len(f) - 1)

    return np.stack([np.mean([gram(b) for b in g], 0) for g in people])


def ridge(train, p):
    m = train.mean(0)
    g = m[:-1, :-1]
    w = np.linalg.solve(g + p * np.diag(np.maximum(1e-12, g.diagonal())), m[:-1, -1])
    return np.r_[w, -1]


def refit(train):
    def score(group, p):
        vals = []
        for j, t in enumerate(group):
            w = ridge(np.delete(group, j, 0), p)
            vals.append(w @ t @ w)
        return np.array(vals)

    out = []
    for i, held in enumerate(train):
        sub = np.delete(train, i, 0)
        p = min(sim.PENALTIES, key=lambda p: score(sub, p).mean())
        w = ridge(sub, p)
        out.append(w @ held @ w)
    return np.array(out)


def fraction_fit(train):
    # Column 2 of the transformed moments now represents log(CpG / total).
    a = np.eye(10)
    a[1, 2] = -1
    gram = a.T @ train @ a

    def fit(sub, p):
        m = sub.mean(0)
        g = m[np.ix_([0, 2], [0, 2])]
        v = np.linalg.solve(
            g + p * np.diag(np.maximum(1e-14, g.diagonal())), m[[0, 2], 9]
        )
        if v[1] > 0:
            return sim.estimate(m, "depth", p)
        w = np.zeros(10)
        w[[0, 2, 9]] = [*v, -1]
        return w

    def err(p):
        loss = 0.0
        for j, m in enumerate(gram):
            w = fit(np.delete(gram, j, 0), p)
            loss += w @ m @ w
        return loss

    return a @ fit(gram, min(sim.PENALTIES, key=err))


def direction(train, people):
    t, within, between, same, different, fractions = split(people)
    coefs = {name: sim.fit(train, name)[0] for name in sim.MODELS}
    coefs["fraction"] = fraction_fit(train)
    losses = {name: w @ t @ w for name, w in coefs.items()}
    for name in ("labels", "basic", "all", "interactions"):
        losses[name] = refit(label_moments(people, name))
    report = {
        "colonies": sum(len(x) for g in people for b in g for x in b.values()),
        "mixed_groups": sum(len(b) > 1 for g in people for b in g),
        "people_with_mix": sum(any(len(b) > 1 for b in g) for g in people),
        "mse": {name: v.mean() for name, v in losses.items()},
        "fraction_coefs": coefs["fraction"][:3].tolist(),
        "different_pair_fraction": 1 - fractions.mean(),
    }
    for k in ("linked", "fraction"):
        report[k] = {
            name: compare(losses[name], losses[k]) for name in losses if name != k
        }
    report["labels_vs_zero"] = compare(losses["zero"], losses["labels"])
    report["state_effect"] = compare(losses["basic"], losses["all"])

    def piece(gram, weight):
        v = {name: (w @ gram @ w).mean() for name, w in coefs.items()}
        return {
            "linked_error_contribution": v["linked"],
            "saved_vs_total": v["total"] - v["linked"],
            "conditional_gain": 100 * (1 - v["linked"] / v["total"])
            if weight > 0 and v["total"] > 0
            else None,
        }

    report["split"] = {
        "within": piece(within, 1),
        "between": piece(between, 1),
        "same_pairs": piece(same, fractions.mean()),
        "different_pairs": piece(different, 1 - fractions.mean()),
    }
    return report


def analyze(raw):
    out = {}
    for name, thresh in [("primary_inventory", 3), ("all_states", 1)]:
        panels = {s: nested(raw, s, thresh) for s in STUDIES}
        out[name] = {
            s: direction(split(panels[STUDIES[1 - i]])[0], panels[s])
            for i, s in enumerate(STUDIES)
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = analyze(load(args.folder)[0])
    text = json.dumps(clean(data), indent=2, allow_nan=False) + "\n"
    if args.check:
        if (HERE / "mixture.json").read_text() != text:
            raise SystemExit("Mixture analysis mismatch")
        print("Cell mixture checks matched.")
    else:
        print(text, end="")
