"""Prepare aggregate observations for the BioTwinBench 2.0 pilot. No participant rows."""

import argparse
import csv
import hashlib
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean, pstdev

from biotwinbench.simulators import aging

SOURCE = "d17808caa67130a4758dd681ad033f4ffbcdb8b73b384aaa5c3f0b5451883949"
COLUMNS = (
    "Telomere_Length",
    "Doubling_Rate_DI",
    "DNAmSen",
    "Basal_Respiration",
    "Max_Respiration",
    "Horvath2",
    "IL6_Normalized",
)
LINES = ("hFB6", "hFB7", "hFB8", "hFB12", "hFB13", "hFB14")
ROOT = Path(__file__).resolve().parents[1]


def encode(value):
    return (
        json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n"
    ).encode()


def cells(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Cell study digest mismatch")
    windows = [[[[] for _ in COLUMNS] for _ in range(5)] for _ in LINES]
    seen = set()
    with source.open(encoding="utf-8-sig", newline="") as fh:
        for record in csv.DictReader(fh):
            if (
                record["Study_Part"],
                record["Treatment"],
                record["Replicate_Line"],
            ) != ("2", "Control_21", "1") or record["Cell_Line"] not in LINES:
                continue
            line = LINES.index(record["Cell_Line"])
            passage = int(record["Passage"])
            if (line, passage) in seen:
                raise ValueError("Repeated passage")
            seen.add((line, passage))
            if 11 <= passage <= 30:
                for j, col in enumerate(COLUMNS):
                    if record[col] not in ("", "NA"):
                        x = float(record[col])
                        windows[line][(passage - 11) // 4][j].append(
                            math.log1p(x) if j == 6 else x
                        )
    rows = [
        [[fmean(vals) if vals else None for vals in w] for w in line]
        for line in windows
    ]
    cols = list(zip(*(w for line in rows for w in line[:3]), strict=True))
    mu, sd = [list(map(fn, cols)) for fn in (fmean, pstdev)]

    def standard(row):
        return [
            round((x - m) / s, 8) if x is not None else None
            for x, m, s in zip(row, mu, sd, strict=True)
        ]

    train = {
        "fields": COLUMNS,
        "mean": mu,
        "sd": sd,
        "series": [
            {"group": int(i < 3), "visits": list(map(standard, line[:3]))}
            for i, line in enumerate(rows)
        ],
    }
    return train, [list(map(standard, line[3:])) for line in rows]


def muscle():
    src = ROOT / "evals/aging_muscle"
    sets = [
        json.loads((src / "packet.json").read_text())["development"],
        json.loads((src / "observations.json").read_text()),
    ]
    return [
        [
            {
                "age": row["age"],
                "mode": row["mode"],
                "days": row["days"],
                "study": row["study"],
                **{
                    k: [round(x / row[k][0], 8) for x in row[k][1:]]
                    for k in ("size", "force")
                },
            }
            for row in group
        ]
        for group in sets
    ]


def body_case(args):
    seed, index, test = args
    rng = random.Random(f"v2/{seed}/{index}")
    organs = aging.body.ORGAN_NAMES
    age = rng.randint(60, 83) if test else rng.randint(32, 59)
    injury = index % len(organs)
    severity = round(rng.uniform(0.06, 0.22), 5)
    # Only single shifts in development. Held-out cases combine them.
    repair = round(rng.uniform(0.55, 0.97), 5) if test or index % 2 else 1.0
    clearance = round(rng.uniform(0.45, 0.93), 5) if test or not index % 2 else 1.0
    result = aging.simulate(
        seed=rng.randrange(10**9),
        arm=rng.choice(("original", "reciprocal")),
        end_age=age + 6,
        change_age=age,
        mechanisms=aging.Mechanisms(repair=repair, clearance=clearance),
        injury_age=age,
        injury_organ=organs[injury],
        injury_fraction=severity,
        feedback="combined",
        steps_per_year=6,
    )

    def snapshot(t):
        row = result["trajectory"][age - 20 + t]["tissues"]
        return [
            [round(row[o][k], 8) for k in ("functional", "persistent", "vacant")]
            for o in organs
        ]

    return {
        "age": age,
        "injured": injury,
        "repair": repair,
        "clearance": clearance,
        "visits": [snapshot(t) for t in (0, 1, 2, 4, 6)],
    }


def bodies(seed, test, workers):
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(body_case, [(seed, i, test) for i in range(20)]))


# Aubert et al. (2012), Tables 1-2. First two bulk populations in development.
def blood():
    cols = [
        [7.9, 8.6, 8.8, 8.6, 6.8, 7.0],
        [-126, -74, -70, -89, -144, -155],
        [-43, -28, -27, -51, -32, -39],
        [2.45, 2.67, 2.37, 2.80, 2.28, 2.89],
        [-2.6, -2.9, -2.7, -3.1, -2.3, -2.5],
        [-2.8, -2.9, -2.9, -3.3, -2.3, -2.1],
    ]
    return [
        dict(zip(("length", "child", "slope", "width", "tert", "terc"), r, strict=True))
        for r in zip(*cols, strict=True)
    ]


def build(folder, table, workers):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    cell_a, cell_b = cells(table)
    m_a, m_b = muscle()
    c = read("crypt")
    train = {
        "blood": blood()[:2],
        "cohorts": read("clinical_train") | read("ipop_train"),
        "cells": cell_a,
        "muscle": m_a,
        "crypt": c["train"],
        "organs": aging.body.ORGAN_NAMES,
        "body": bodies("development", False, workers),
    }
    obs = {
        "blood": blood()[2:],
        "cohorts": read("clinical_test") | read("ipop_test"),
        "cells": cell_b,
        "muscle": m_b,
        "crypt": c["test"],
    }
    return train, obs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("table", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for key, panel in zip(
        ("train", "observations"),
        build(args.folder, args.table, args.workers),
        strict=True,
    ):
        (args.folder / (key + ".json")).write_bytes(encode(panel))
