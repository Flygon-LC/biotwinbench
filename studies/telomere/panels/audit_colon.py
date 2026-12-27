"""Numerical audit using feature-space weights, no sample kernels or dual ridge."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import lsqr

from studies.telomere.panels import colon, tissue
from studies.telomere.panels.evaluate import ROOT


def check(folder):
    diffs = solve_all(
        *colon.read(folder, False)[:5], "colon.json", colon.INPUTS, [90, 220]
    )
    diffs.extend(
        solve_all(
            *tissue.data(folder, False)[:5], "tissue.json", tissue.NAMES, [104, 123]
        )
    )
    if not np.isfinite(diffs).all() or max(diffs) > 1e-6:
        raise ArithmeticError(max(diffs))
    print(
        f"Checked {len(diffs)} target losses by independent feature-space solve. Largest difference {max(diffs):.3g}."
    )


def solve_all(x, y, z, t, ix, file, names, positions):
    report = json.loads((ROOT / file).read_text())
    cfg = json.loads((ROOT / "stress.json").read_text())["array"]["settings"]
    diffs = []
    for j, ((use_size, penalty, weight), boost) in enumerate(cfg):
        score = (x - x.mean(0)).T @ (y[:, j] - y[:, j].mean()) / x.std(0)
        top = np.argsort(-abs(score), kind="stable")[: len(ix[j]) if use_size else 20]
        for name, power in [("rich", 0.0), ("added", boost)]:
            variance = np.full(x.shape[1], 1 / x.shape[1])
            variance[top] += weight / len(top)
            variance[ix[j]] += power / len(ix[j])
            scale = np.sqrt(variance)
            avg = y[:, j].mean()
            solution = lsqr(
                x * scale, y[:, j] - avg, damp=np.sqrt(penalty), atol=1e-12, btol=1e-12
            )
            if solution[1] not in (1, 2):
                raise ArithmeticError("iteration limit")
            losses = (z @ (solution[0] * scale) + avg - t[:, j]) ** 2
            for k, s in zip(names, np.split(losses, positions), strict=True):
                diffs.append(abs(s.mean() - report[k[:-3]]["mse"][name][j]))
    return diffs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
