"""Regenerate only three joint moment tables, averaged over people and genes."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_interval import neighborhood_matrix

from .evaluate import GROUPS, ROOT
from .shared import data, first_stage, moments, weights


def build(folder):
    genes, coords, tel, x, y, slices, _ = data(folder, False)
    n = slices["train"].stop
    x = x[: slices["87411"].stop]
    y = y[: len(x)]
    a, b = neighborhood_matrix(genes, coords)
    z = np.dstack([first_stage(x, y, n), (a @ x.T).T, (b @ x.T).T])
    eligible = tel - set().union(*GROUPS.values())
    answer = {}
    for name in ("train", "153470", "87411"):
        s = slices[name]
        mask = np.array([name == "train" or g in eligible for g in genes])
        w, count = weights(y[s], mask)
        joint = moments(z[s], y[s], w).mean(0)
        answer[name] = {
            "pairs": len(w),
            "genes": count,
            "joint": joint.round(12).tolist(),
        }
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    txt = json.dumps(build(args.folder), allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(txt)
    elif txt != (ROOT / "moments.json").read_text():
        raise ValueError("changed moments")
    else:
        print("Cross-products reproduced")
