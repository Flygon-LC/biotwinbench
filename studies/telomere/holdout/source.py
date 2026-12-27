"""Load only pinned public CSV files. Return anonymous arrays in memory."""

import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PIN = "f782b48c4ca9766f49c1dc0345aa91438c66f1b7"
FILES = {
    "data/compiled patient data csv files/exploded_telos_all_patients_df.csv": "af7d0f34baa2e3b1af4be010fcfb9889a69d5297f15eea351c96072ebf203136",
    "notebooks/imrt xgboost predict 4C telo means from individual telos.csv": "61cfbc92884be82397cbb5f58128a9616e35ee062877b487fb1a87cfe767fe12",
    "data/compiled patient data csv files/leave_one_out_ML_df.csv": "5012aef8cb9964b73cd9615a595306a5067f6c5b35a96dafdad5b78c14eabfde",
    "data/compiled patient data csv files/leave_two_out_ML_df.csv": "8028b39dcbf26c0f1658ec92b92d4911c23f68a5b4b46c812014ee50ce269b4c",
    "data/compiled patient data csv files/leave_thr_out_ML_df.csv": "40e755abbf13cb078f2d196d9ea44d35d73ee9d7aab82d4ae17f7a81926b7177",
}


def require(ok):
    if not ok:
        raise ValueError("Source integrity or grouping failure")


def rows(root, k):
    path = list(FILES)[k]
    f = Path(root) / Path(path).name
    require(hashlib.sha256(f.read_bytes()).hexdigest() == FILES[path])
    with f.open(encoding="utf8", newline="") as data:
        reader = csv.reader(data)
        next(reader)
        yield from reader


def heldouts(records, ids, y, size):
    panels = defaultdict(dict)
    for pred, label, who, omitted in records:
        group = tuple(map(int, re.findall(r"\d+", omitted.split("#")[1])))
        who = int(float(who))
        require(
            len(set(group)) == size
            and set(group) <= set(ids)
            and who not in panels[group]
        )
        require(abs(float(label) - y[ids.index(who)]) < 1e-7)
        panels[group][who] = float(pred)
    require(
        len(panels) == len(ids) - size + 1
        and all(set(d) == set(ids) for d in panels.values())
    )
    matrix = np.array([[d[i] for i in ids] for d in panels.values()])
    missing = np.array([[i in group for i in ids] for group in panels])
    require(missing.any(axis=0).all() and np.isfinite(matrix).all())
    return matrix, missing


def load(root):
    source = defaultdict(list)
    for who, visit, _, value in rows(root, 0):
        if visit[0] in "124":
            source[int(float(who)), int(visit[0])].append(float(value))
    ids = sorted(i for i, t in source if t == 4)
    require(len(ids) == 14)
    all_spots = np.array([[source[i, t] for t in (1, 2, 4)] for i in ids])
    require(all_spots.shape == (14, 3, 4600) and np.isfinite(all_spots).all())
    spots = all_spots[:, :2].copy()
    y = all_spots[:, 2].mean(-1)
    counter = Counter()
    predictions = defaultdict(list)
    for val, cond, who, label, pred in rows(root, 1):
        i = ids.index(int(float(who)))
        require(abs(float(label) - y[i]) < 1e-7)
        counter[i, int(float(cond)), round(float(val), 7)] += 1
        predictions[i].append(float(pred))
    # CSV writers differ in final decimals. Require injective matching within each sample.
    test = np.zeros_like(spots, dtype=bool)
    for i, c in np.ndindex(spots.shape[:2]):
        series = spots[i, c].tolist()
        require(len(set(series)) == len({round(v, 7) for v in series}))
        for j, v in enumerate(series):
            key = (i, c, round(v, 7))
            if counter[key]:
                test[i, c, j] = True
                counter[key] -= 1
    require(not any(counter.values()) and (test.sum(-1) == 920).all())
    seen = np.array([np.mean(predictions[i]) for i in range(len(ids))])
    return (
        spots,
        y,
        test,
        seen,
        [heldouts(rows(root, s + 1), ids, y, s) for s in (1, 2, 3)],
    )
