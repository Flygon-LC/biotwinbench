"""Retrospective post-freeze check with approximate dates in a further fibroblast panel."""

import itertools
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import fresh, sources
from .evaluate import HERE, gain

PLAN = "527d688c5658e6aede4fe5e31284d201b982d74fc5e34776c56ace0975d68373"
MODEL = "49a631e46ac8dade5cd02efc6c5b152c7673fd530041a2fa438a3bd6a2944396"


def lengths(root):
    import pymupdf

    with pymupdf.open(root / "FRDA.pdf") as f:
        pix = pymupdf.Pixmap(f, 86)
        a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(1041, 1420)
    h = []
    for x in [
        146,
        173,
        200,
        268,
        294,
        320,
        388,
        415,
        442,
        509,
        536,
        563,
        631,
        657,
        684,
    ]:
        block = (a[590:947, x - 10 : x + 10] < 230).sum(1) > 14
        first = np.flatnonzero(
            np.convolve(block.astype(int), np.ones(12), "valid") == 12
        )[0]
        h.append(968 - (first + 590))
    return np.asarray(h).reshape(5, 3)


def panel(bars, rng=None):
    def change(n, size):
        return 0 if rng is None else rng.uniform(-n, n, size=size)

    days = np.array([384, 511, 741]) + change(14, 3)
    intervals = np.diff(days) * 180 / 655
    growth = (
        (380 + change(17, 5) - np.array([304, 277, 270, 310, 332]) - change(12, 5))
        * 80
        / 395.5
    )
    y = (bars + change(2, bars.shape)) * 25 / 413
    return np.column_stack([np.tile(intervals, (5, 1)), y[:, :2], growth]), y[:, 2]


def predictions(cards, x):
    g, t, first, second, d = x.T
    v = d / g
    s = np.exp(np.mean(np.log(v)))
    pair = [
        fresh.apply_one(cards[key], t, g, np.log(second) - np.log(first), v, s)
        for key in ("salpea", "sturm")
    ]
    return {k: (pair[0][k] + pair[1][k]) / 2 for k in pair[0]}


def score(cards, x, later):
    pred = predictions(cards, x)
    y = np.log(later) - np.log(x[:, 3])
    return {k: np.mean((v - y) ** 2) for k, v in pred.items()}


def build(folder):
    if sha256((HERE / "EXTERNAL.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("External plan mismatch")
    data = (HERE / "coefficients.json").read_bytes()
    if sha256(data).hexdigest() != MODEL:
        raise ValueError("Forecast coefficients changed")
    cards = json.loads(data)
    root = sources.cache(folder)
    bars = lengths(root)
    x, y = panel(bars)
    with TemporaryDirectory(dir=root) as temp:
        early = Path(temp) / "early.csv"
        later = Path(temp) / "later.csv"
        early.write_text(
            fresh.EARLY
            + "\n"
            + "".join(
                f"{j},{j}," + ",".join(map(str, row)) + "\n" for j, row in enumerate(x)
            )
        )
        pin = fresh.freeze(early)[0]
        later.write_text(
            "series,later\n" + "".join(f"{j},{jval}\n" for j, jval in enumerate(y))
        )
        official = fresh.score(early, later, pin)
    for k, v in score(cards, x, y).items():
        np.testing.assert_allclose(v, official["mse"][k])
    rng = np.random.default_rng(6618)
    diffs = []
    for _ in range(2000):
        mse = score(cards, *panel(bars, rng))
        diffs.append([gain(mse[k], mse["scaled"]) for k in official["checks"]])
    checks = {
        k: {"lowest": min(v), "highest": max(v), "better": int(np.sum(np.array(v) > 0))}
        for k, v in zip(official["checks"], zip(*diffs, strict=True), strict=True)
    }
    perms = []
    for path in itertools.permutations(x[:, -1]):
        alt = x.copy()
        alt[:, -1] = path
        perms.append(score(cards, alt, y)["scaled"])
    return {
        "plan": PLAN,
        "coefficients": MODEL,
        "result": official,
        "jitter": checks,
        "permutations": {
            "n": len(perms),
            "at_least_as_good": sum(bool(u <= perms[0] + 1e-14) for u in perms),
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
