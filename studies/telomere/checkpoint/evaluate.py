"""Reproduce the two pre-specified comparisons and transfer diagnostics."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_checkpoint import (
    midrank,
    nested,
    standardize,
    transfer,
)

from .sources import digest, leukemia, lymphoma, verify

ROOT = Path(__file__).parent
PLAN = "18348773e729d8012590d8ae51b3a3009134437a7bbb12fed9b4d63585ee3033"


def simple(x, y):
    i = np.arange(len(x))
    return np.array([np.polyval(np.polyfit(x[i != j], y[i != j], 1), x[j]) for j in i])


def residuals(d, growth):
    x = d[:, : 8 if growth else 7]
    y = d[:, -1]
    pred = {
        "mean": (y.sum() - y) / (len(y) - 1),
        "repeat": x[:, 0],
        "linear": simple(x[:, 0], y),
        "baseline": nested(x[:, :6], y),
        "rna": nested(x[:, :7], y),
    }
    if growth:
        pred.update(
            add=nested(x, y),
            link=nested(x, y, product=True),
            curve=nested(x, y, squares=True),
            both=nested(x, y, product=True, squares=True),
        )
    return {k: v - y for k, v in pred.items()}


def gain(ref, model):
    return 100 * (1 - np.mean(model**2, axis=-1) / np.mean(ref**2, axis=-1))


def interval(a):
    return np.percentile(a, [2.5, 97.5]).tolist()


def compare(d, growth=False):
    n = len(d)
    err = residuals(d, growth)
    scores = {
        k: {"mse": np.mean(e * e), "mae": np.mean(abs(e))} for k, e in err.items()
    }
    rng = np.random.default_rng(4801)
    draws = rng.integers(n, size=(10000, n))
    omit = [residuals(np.delete(d, i, axis=0), growth) for i in range(n)]
    reports = {}
    for k, v in (
        [("add", "link"), ("curve", "both")] if growth else [("baseline", "rna")]
    ):
        drops = np.array([gain(o[k], o[v]) for o in omit])
        lo, hi = interval(gain(err[k][draws], err[v][draws]))
        reports[v] = {
            "control": k,
            "gain": gain(err[k], err[v]),
            "interval": [lo, hi],
            "delete": [drops.min(), drops.max()],
            "wins": int(np.sum(abs(err[k]) > abs(err[v]))),
            "pass": bool(
                scores[v]["mse"] < min(scores["linear"]["mse"], scores[k]["mse"])
                and lo > 0
                and drops.min() > 0
            ),
        }
    return {"n": n, "scores": scores, "tests": reports}


def outside(d, other):
    x = d[:, [0, 6]]
    y = d[:, -1]
    base = transfer(x[:, :1], y, other[:, :1])
    obs = other[:, -1]
    e = base - obs

    def call(marker):
        t = other[:, [0, marker]]
        z = transfer(x, y, t) - obs
        # Cache the linear dependence of predictions on the standardized activity ranks.
        signal = standardize(midrank(t[:, 1])[:, None], midrank(t[:, 1])[:, None])[
            0
        ].ravel()
        opp = t.copy()
        opp[:, 1] = -opp[:, 1]
        rev = transfer(x, y, opp) - obs
        shift = (rev + z) / 2
        beta = ((z - rev) / 2) @ signal / len(signal)
        all_err = shift + beta * np.array(list(itertools.permutations(signal)))
        if not np.allclose(all_err[0], z):
            raise ValueError("permuted rank reconstruction")
        drops = [gain(np.delete(e, j), np.delete(z, j)) for j in range(len(z))]
        return {
            "mse": np.mean(z * z),
            "mae": np.mean(abs(z)),
            "gain": gain(e, z),
            "as_good": int(
                np.sum(np.mean(all_err**2, axis=1) <= np.mean(z * z) + 1.0e-10)
            ),
            "delete": [min(drops), max(drops)],
        }

    return {
        "n": len(other),
        "mse": np.mean(e**2),
        "mae": np.mean(abs(e)),
        "repeat": np.mean((other[:, 0] - obs) ** 2),
        "adjusted": call(1),
        "raw": call(2),
    }


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [rounded(val) for val in v]
    if isinstance(v, float):
        return round(v, 9)
    return v


def run(folder, download):
    if digest(ROOT / "PLAN.md") != PLAN:
        raise ValueError("plan changed")
    folder = verify(folder, download)
    all_cases = leukemia(folder / "cll.docx")
    d = all_cases[np.isfinite(all_cases[:, 6])]
    primary = compare(d)
    rng = np.random.default_rng(4802)
    original = primary["scores"]["rna"]["mse"]
    shuffled = []
    for _ in range(199):
        x = d[:, :7].copy()
        x[:, 6] = rng.permutation(x[:, 6])
        shuffled.append(np.mean((nested(x, d[:, -1]) - d[:, -1]) ** 2))
    primary["as_good"] = int(np.sum(np.array(shuffled) <= original))
    return rounded(
        {
            "primary": primary,
            "increasing": compare(d[d[:, 8] == 1]),
            "growth": compare(d[np.isfinite(d[:, 7])], True),
            "transfer": outside(d, lymphoma(folder / "2363336.pdf")),
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = run(a.folder, a.download)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.write_text(text)
    elif text != (ROOT / "results.json").read_text():
        raise ValueError("result changed")
    print("All forecast checks finished")


if __name__ == "__main__":
    main()
