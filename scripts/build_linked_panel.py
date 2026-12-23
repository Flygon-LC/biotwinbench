"""Build aggregate train and test moments. No participant rows or keys are exported."""

import argparse
import hashlib
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean

from biotwinbench.challenge.twin_v2 import draw_seed, read, serialized
from scripts import build_linked_sources as sources
from scripts import build_linked_walk as walk


def standardize(col, train, clip):
    def stats(values):
        avg = fmean(values[i] for i in train)
        sd = sqrt(fmean((values[i] - avg) ** 2 for i in train))
        return avg, sd or 1.0

    if clip:
        avg, sd = stats(col)
        col = [min(avg + 3 * sd, max(avg - 3 * sd, v)) for v in col]
    avg, sd = stats(col)
    return [(v - avg) / sd for v in col], avg, sd


def matrix(cols, subset):
    return [
        [round(fsum(a[i] * b[i] for i in subset) / len(subset), 12) for b in cols]
        for a in cols
    ]


def split(rows, slug, seed):
    order = sorted(
        range(len(rows)),
        key=lambda i: hashlib.sha256(f"{seed}|{slug}|{rows[i][0]}".encode()).digest(),
    )
    for j in range(5):
        held = sorted(order[j::5])
        yield sorted(set(order).difference(held)), held


def columns(rows, binary, train):
    x = list(zip(*(c + e for _, c, e, _ in rows), strict=True))
    y = list(
        zip(
            *(
                [v if binary else v - c[i] for i, v in enumerate(values)]
                for _, c, _, values in rows
            ),
            strict=True,
        )
    )
    xs = [standardize(col, train, True)[0] for col in x]
    ys, mean, sd = zip(*(standardize(col, train, False) for col in y))
    return xs + list(ys), mean, sd


def aggregate(rows, slug, seed, panel):
    if len(rows) != panel["count"] or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Unexpected panel count or duplicate")
    folds = []
    for train, held in split(rows, slug, seed):
        cols, mean, sd = columns(rows, panel["binary"], train)
        folds.append(
            {
                "train": matrix(cols, train),
                "test": matrix([[1.0] * len(rows)] + cols, held),
                "mean": [round(v, 12) for v in mean],
                "sd": [round(v, 12) for v in sd],
                "n": len(train),
                "held": len(held),
            }
        )
    return folds


def build(folder, root):
    packet = read(root / "packet.json")
    seed = draw_seed(read(root / "manifest.json")["files"])
    data = sources.load(folder) | walk.load(folder)
    moments = {
        slug: aggregate(data[slug], slug, seed, panel)
        for slug, panel in packet["panels"].items()
    }
    return {"seed": seed, "moments": moments}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    arg.add_argument("--archive", type=Path, default=Path("evals/linked_v21"))
    arg.add_argument("--check", action="store_true")
    args = arg.parse_args()
    raw = serialized(build(args.folder, args.archive))
    target = args.archive / "moments.json"
    if args.check:
        if raw != target.read_bytes():
            raise SystemExit("Aggregate mismatch")
        print("Aggregate replay matches")
    else:
        target.write_bytes(raw)
