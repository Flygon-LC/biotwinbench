"""Independent archive rescore with Python's standard library and decimal arithmetic."""

import csv
import itertools
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import mean


def calculate(root):
    def read(name):
        with (root / name).open() as inp:
            data = csv.reader(inp)
            next(data)
            yield from data

    future = defaultdict(list)
    observed = defaultdict(list)
    for i, c, _, x in read("exploded_telos_all_patients_df.csv"):
        if c.startswith("4 "):
            future[int(D(i))].append(D(x))
        if c[0] in "12":
            observed[int(D(i)), int(c[0]) - 1].append(D(x))
    y = {i: mean(xs) for i, xs in future.items()}

    def score(p):
        center = mean(y.values())
        return float(
            1
            - sum((y[i] - p[i]) ** 2 for i in y)
            / sum((v - center) ** 2 for v in y.values())
        )

    held = {}
    for k in ("one", "two", "thr"):
        h = defaultdict(list)
        for pred, truth, who, excluded in read(f"leave_{k}_out_ML_df.csv"):
            i = int(D(who))
            if i in map(int, re.findall(r"\d+", excluded)):
                if abs(D(truth) - y[i]) > D("1e-7"):
                    raise ValueError("Target mismatch")
                h[i].append(D(pred))
        held[k] = score({i: mean(a) for i, a in h.items()})
    selected = defaultdict(list)
    fit = defaultdict(list)
    for x, c, i, _, pred in read(
        "imrt xgboost predict 4C telo means from individual telos.csv"
    ):
        selected[int(D(i)), int(D(c))].append(D(x))
        fit[int(D(i))].append(D(pred))
    # Match independently by nearest recorded decimal. Assert no two candidates.
    training = defaultdict(list)
    test = defaultdict(list)
    for key, vals in selected.items():
        counter = Counter(observed[key])
        source = sorted(counter)
        if min(b - a for a, b in itertools.pairwise(source)) < D("2e-8"):
            raise ValueError("Ambiguous decimal")
        from bisect import bisect_left

        for v in vals:
            j = bisect_left(source, v - D("1e-8"))
            x = source[j]
            if abs(v - x) > D("1e-8") or counter[x] == 0:
                raise ValueError("Spot mismatch")
            counter[x] -= 1
            test[key[0]].append(x)
        for x in counter.elements():
            training[x].append(key[0])
    if any(len(set(ids)) > 1 for ids in training.values()) or any(
        len(t) != 1840 for t in test.values()
    ):
        raise ValueError("Premise of bound failed")
    misses = {i: sum(x not in training for x in vals) for i, vals in test.items()}
    if any(
        training[x][0] != i for i, vals in test.items() for x in vals if x in training
    ):
        raise ValueError("Ambiguous match")
    return {
        "held": held,
        "spot": score({i: mean(p) for i, p in fit.items()}),
        "misses": sum(misses.values()),
        "worst": max(misses.values()),
        "floor": 1 - (max(misses.values()) / 1840) ** 2,
    }


if __name__ == "__main__":
    print(calculate(Path(sys.argv[1])))
