"""A coarse, aggregate-only curve for the final stage, with the exact maximizing cut."""

import json
from pathlib import Path

import numpy as np

from .limit import SEED, split
from .sources import LABELS

ROOT = Path(__file__).resolve().parent


def profile(data):
    rec = json.loads((ROOT / "limit.json").read_text())["far"]["records"][0]
    rng = np.random.default_rng(SEED)
    mask = [i for i in range(len(LABELS)) if min(len(data[j][i]) for j in (3, 5)) >= 20]
    arrays = [split(data[3][i], rng)[1] for i in mask]
    w = np.array([rec["weights"].get(LABELS[i], 0.0) for i in mask])

    def contrast(ticks):
        return w @ np.stack(
            [np.searchsorted(x, ticks, "right") / len(x) for x in arrays]
        )

    full = np.unique(np.concatenate(arrays))
    v = contrast(full)
    best = int(full[np.argmax(v)])
    if abs(v.max() - rec["ceiling"]) > 1e-7:
        raise ValueError("Threshold ceiling mismatch")
    grid = np.unique(np.r_[np.arange(0, 20001, 100), best])
    return {
        "ticks": grid.tolist(),
        "gap": np.round(100 * contrast(grid), 6).tolist(),
        "best": best,
    }
