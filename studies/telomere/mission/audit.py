"""Reconstruct the primary errors directly from the pinned CSV by normal equations."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def check(path):
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "d12cacd656d2ad0112ffd36ea93b5a62b23c31be0de995ec4fb76efa452031b2"
    ):
        raise ValueError("Changed input")
    people = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            day = int(row["Mission_Day"][1:]) if row["Mission_Day"] != "BM" else 0
            for name in ["cf", "g"]:
                if row[name + "TEL_Cq"] not in ("NA", ""):
                    people[row["AA"]][day, name] = float(row[name + "HGF_Cq"]) - float(
                        row[name + "TEL_Cq"]
                    )
    scores = json.loads((HERE / "results.json").read_text())
    for key, a, b in [("genomic", "g", "cf"), ("cell_free", "cf", "g")]:
        blocks = []
        for record in people.values():
            data = []
            for j, (t, future) in enumerate([(0, 3), (3, 8), (8, 11), (11, 15)]):
                if not all(k in record for k in [(t, a), (future, a), (t, b)]):
                    continue
                level = record[t, a]
                mean = np.mean([v for (s, k), v in record.items() if k == a and s <= t])
                data.append(
                    [
                        record[future, a] - level,
                        record[t, b],
                        level,
                        record[0, a],
                        mean,
                        *[int(i == j) for i in range(4)],
                    ]
                )
            if data:
                blocks.append(np.array(data))
        errors = []
        for i, test in enumerate(blocks):
            train = np.vstack(blocks[:i] + blocks[i + 1 :])
            n = len(train)
            x = train[:, 2:]
            sd = x.std(axis=0)
            sd[sd < 1e-10] = np.inf
            design = np.vstack([train, test])[:, 2:]
            z = np.c_[np.ones(len(design)), (design - x.mean(0)) / sd]
            h = z @ np.linalg.solve(
                z[:n].T @ z[:n] + np.diag([0] + [n * 0.1] * 7), z[:n].T
            )
            fit = h @ train[:, :2]
            sse = ((fit[:n] - train[:, :2]) ** 2).sum(0)
            denom = (np.eye(n) - h[:n]) ** 2
            factor = np.sqrt(denom.sum() / n / (1 + (h[n:] ** 2).sum(1)))
            pred = fit[n:, 0]
            extra = 0.168531 * (test[:, 1] - fit[n:, 1]) * np.sqrt(sse[0] / sse[1])
            predictions = np.column_stack(
                [
                    pred,
                    pred + extra * factor,
                    pred + extra,
                    pred - extra * factor,
                    test[:, 4] - test[:, 2],
                    np.zeros(len(test)),
                ]
            )
            errors.append(np.mean((predictions - test[:, 0, None]) ** 2, axis=0))
        rmse = np.sqrt(np.mean(errors, axis=0))
        labels = ["base", "linked", "raw", "opposite", "history", "repeat"]
        for k, e in zip(labels, rmse, strict=True):
            if round(float(e), 7) != scores[key]["scores"][k]["rmse"]:
                raise ValueError(f"Independent score mismatch for {key} {k}")
        print(key, len(blocks), sum(map(len, blocks)), len(labels), "errors match.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    check(p.parse_args().directory / "mission-cfRTL.csv")
