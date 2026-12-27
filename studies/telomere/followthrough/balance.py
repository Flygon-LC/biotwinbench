"""A two-by-two reference crossover with a second algebraic check."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_followthrough import normal, residuals, slope

from .evaluate import REPEATS, ROOT, SEED, gain, samples, splits
from .sources import read


def compare(age, c, link, raw=False):
    n = len(c)
    tt, a, mm, b = c.T
    z = np.c_[a - tt, b - tt, a - mm, b - mm]
    if not raw:
        z = np.column_stack([normal(x, np.arange(n)) for x in z.T])
    losses = {k: np.zeros((n, 2)) for k in ("fixed", "local", "zero")}
    check = np.zeros(n)
    for r in range(REPEATS):
        for train, test in splits(age, False, 5, SEED + r):
            h = (age - age[train].mean()) / 10.0
            x = np.c_[np.ones(n), h, h * h]
            e = z - x @ np.linalg.lstsq(x[train], z[train], rcond=None)[0]
            t1, t2, m1, m2 = e[test].T
            # Difference of opposite and matched mean losses, independently expanded.
            check[test] += link * (t1 - t2) * (m1 - m2) / REPEATS
            for i in range(2):
                for j in range(2):
                    fit = slope(e[train][:, [i, 2 + j]])
                    for k, v in [("fixed", link), ("local", fit), ("zero", 0.0)]:
                        losses[k][test, int(i != j)] += (
                            e[test, i] - v * e[test, 2 + j]
                        ) ** 2 / (2 * REPEATS)
    match, separate = losses["fixed"].T
    np.testing.assert_allclose(separate - match, check, atol=1e-11)
    if raw and check.min() < -1e-10:
        raise ArithmeticError("Raw identity failed")
    ix = samples(n)
    zero = losses["zero"][:, 0]
    np.testing.assert_allclose(zero, losses["zero"][:, 1], atol=1e-12)
    out = {"n": n, "fixed_loss_delta": float(check.mean())}
    for k in ("fixed", "local"):
        a, b = losses[k].T
        out[k] = {
            "match_vs_zero": gain(zero, a, ix),
            "opposite_vs_zero": gain(zero, b, ix),
            "match_vs_opposite": gain(b, a, ix),
        }
    return out


def run(folder):
    d = read(folder, "cn")
    link = slope(residuals(d["age"], d["t"], d["m"], np.arange(len(d["age"]))))
    out = {}
    for key in ["leukocyte", "plasma"]:
        v = read(folder, "de", plasma=key == "plasma")
        age, c = v["age"], v["cycles"]
        med = np.median(c, 0)
        mask = (abs(c - med) <= 3 * 1.4826 * np.median(abs(c - med), 0)).all(1)
        out[key] = {
            "rank": compare(age, c, link),
            "trimmed": compare(age[mask], c[mask], link),
            "raw": compare(age, c, link, True),
        }
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda s: round(float(s), 7)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run(args.folder)
    path = ROOT / "balance.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise ValueError("Crossover mismatch")
        print("Crossover reproduced")
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
