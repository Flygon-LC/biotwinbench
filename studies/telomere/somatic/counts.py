"""Additional checks of multiplicity in the two study tables."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_somatic import Transfer, odds

from .evaluate import HERE, N, bounds, clean, load
from .sources import select


def count(person):
    start = min(min(v) for v in person.values())
    return sum(start in v and v[start][0] >= 0.02 for v in person.values())


def pairs(b):
    rows = []
    for i, person in enumerate(np.unique(b.person)):
        for left, right in combinations(np.flatnonzero(b.person == person), 2):
            if b.group[left] != b.group[right] and b.gap[left] == b.gap[right]:
                rows.append((i, left, right))
    return np.array(rows).T


def check(a, b, prior, paired=False):
    t = Transfer(a, b, prior)
    d = {"train": t.train.n, "test": t.target.n}
    ix = np.arange(t.target.n)
    if paired:
        ix, l, r = pairs(b)
        d.update({"test": len(set(ix)), "pairs": len(ix)})
    unique, inv, n = np.unique(ix, return_inverse=True, return_counts=True)

    def score(pred, wt):
        if paired:
            w = wt[inv] / n[inv]
            err = {k: z - odds(b.end) for k, z in pred.items()}
            loss = {k: w @ np.square(e[l] - e[r]) for k, e in err.items()}
        else:
            loss = t.scores(pred, wt)
        return {
            k: 100 * (1 - loss["linked"] / loss[k])
            for k in ("history", "group", "repeat")
        }

    d["gain"] = score(t.predict()[0], np.ones(len(unique)) / len(unique))
    rng = np.random.default_rng(71233)
    draws = []
    for _ in range(N):
        pred = t.predict(t.train.draw(rng), models=["history", "group", "linked"])[0]
        w = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)))
        draws.append(score(pred, w / len(unique)))
    d["bounds"] = bounds(draws)
    return d


def run(folder):
    keys, traits, _, people = load(folder)
    c = [np.array([count(v) for v in cohort]) for cohort in people]
    d = {
        "plan": sha256((HERE / "COUNTS.md").read_bytes()).hexdigest(),
        "multiplicity": [
            {"one": int(sum(z == 1)), "multiple": int(sum(z > 1))} for z in c
        ],
    }
    all_people = [select(p, keys) for p in people]
    single = [
        select([p for p, k in zip(cohort, z, strict=True) if k == 1], keys)
        for cohort, z in zip(people, c, strict=True)
    ]
    for k, sets in [
        ("single_in_US", [all_people[0], single[1]]),
        ("single_in_both", single),
        ("within", all_people),
    ]:
        d[k] = {
            name: check(sets[i], sets[1 - i], traits["uk"], k == "within")
            for i, name in enumerate(["US", "Italy"])
        }
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(clean(run(args.folder)), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    file = HERE / "counts.json"
    if args.check:
        if file.read_text() != text:
            raise ValueError("Counts check changed")
        print("Multiplicity checks agree.")
    else:
        file.write_text(text)
