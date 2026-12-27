"""A time-preserving negative control for the extra measurement."""

import argparse
import json
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_visits import innovations, update

from .evaluate import HERE, RHO, clean, load

PLAN = "5212eb64d1bded38526d3ee6f62328f4e8c48759440dbda0d03c0bd290f56460"


def compare(x, ref, target):
    keep = np.isfinite(x[:, :, 0]).all(axis=1)
    if keep.sum() != 4:
        raise ValueError("Unexpected roster")
    x, ref = x[keep], ref[keep]
    a = 1 - target
    end = 2 + target
    if not np.isfinite(x[:, : end + 1, a]).all():
        raise ValueError("Need complete source histories")

    def trial(perm):
        u, v = x.copy(), ref.copy()
        u[:, :, a] = x[list(perm), :, a]
        v[:, :, a] = ref[list(perm), :, a]
        p = innovations(u, v, target)
        p = p.subset((p.step > 0) & (p.step <= end))
        errors = []
        for who in range(len(x)):
            test = p.person == who
            if not test.any():
                raise ValueError("Missing target")
            train = ~test
            y = p.change[test]
            scale = RHO * np.sqrt(
                np.mean(p.change[train] ** 2) / np.mean(p.other[train] ** 2)
            )
            # Compare to the main implementation independently.
            if not np.allclose(
                update(p, who, RHO)["plus"],
                scale * p.other[test],
                rtol=1e-9,
                atol=1e-12,
            ):
                raise ValueError("Correction differs")
            peers = np.array(
                [np.mean(p.other[train & (p.step == j)]) for j in p.step[test]]
            )
            errors.append(
                np.mean(
                    np.array([y, y - scale * p.other[test], y - scale * peers]) ** 2,
                    axis=1,
                )
            )
        return np.mean(errors, axis=0), len(p.person)

    ordered = [trial(idx) for idx in permutations(range(4))]
    original, n = ordered[0]
    values = np.stack([v for v, _ in ordered])
    if not np.allclose(values[:, 0], original[0]) or not all(
        size == n for _, size in ordered
    ):
        raise ValueError("Target change under reassignment")
    gains = 100 * (1 - values[:, 1] / original[0])
    return {
        "people": 4,
        "transitions": n,
        "matched": gains[0],
        "common_time": 100 * (1 - original[2] / original[0]),
        "median_wrong": np.median(gains[1:]),
        "at_least_as_good": int(sum(gains >= gains[0] - 1e-10)),
        "assignments": len(gains),
    }


def study(folder):
    if sha256((HERE / "MATCH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Incorrect plan")
    x, ref = load(folder)
    return {
        "plan": PLAN,
        "genomic": compare(x, ref, 0),
        "cell_free": compare(x, ref, 1),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "match.json"
    text = json.dumps(clean(study(args.directory)), indent=2, allow_nan=False) + "\n"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Match differs")
        print("Matching checks pass.")
    else:
        path.write_text(text)
