"""Check sensitivity to chart resolution and the direction of the measurement test."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from biotwinbench.simulators.telomere_damage import fit

from .evaluate import paired, resample, trim
from .robust import diff
from .sources import HERE, figures

PLAN = "9a1bd474d173958f2f3912a81f65afc8273e4a8e5a2e0949185642f83e978561"


def choices(a, r):
    return np.unique(np.sign(a + np.arange(-2 * r, 2 * r + 1)))


def attainable(lengths, rates, r):
    lo = []
    hi = []
    for i, (first, other) in enumerate(zip(*[diff(-a) for a in lengths], strict=True)):
        outcomes = np.unique([np.sign(diff(y)[i]) for y in rates])
        possibilities = []
        for a, b, c in product(choices(first, r), choices(other, r), outcomes):
            possibilities.append(
                [0.5 + 0.5 * a * c, 0.5 + 0.5 * b * c, 0.5 * (a - b) * c]
            )
        lo.append(np.min(possibilities, 0))
        hi.append(np.max(possibilities, 0))
    return dict(
        zip(
            ("BJ", "MRC5", "difference"),
            np.stack([np.sum(lo, 0), np.sum(hi, 0)], axis=1).tolist(),
            strict=True,
        )
    )


def reverse(x, l, s, rates, mask):
    ref = np.column_stack([x, l])[mask]
    extended = np.column_stack([ref, np.log1p(rates[mask])])
    y = s[mask]
    baseline = fit(ref, y, ref)[0] - y
    linked = fit(extended, y, extended)[0] - y
    return paired(baseline, linked, resample(len(y)))


def selected(folder):
    figures(folder, False)
    with Image.open(folder / "coloc.jpg") as img:
        a = np.asarray(img.convert("L"))
    out = {}
    for k, x in zip(
        ["6p", "17q", "9q", "7q", "17p"], [125, 207, 289, 372, 454], strict=True
    ):
        col = (a[256:574, x - 15 : x + 16] < 110).mean(1)
        out[k] = (574 - (256 + np.flatnonzero(col > 0.85)[0])) * 30 / 322
    return out


def run(profiles, auto, spots):
    if sha256((HERE / "AUDIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("audit changed")
    x, l, s, rates = [
        np.asarray(profiles[k], float) for k in ["controls", "length", "signal", "zou"]
    ]
    keep = np.ones(x.shape[0], bool)
    no_six = np.asarray([arm[:-1] != "6" for arm in profiles["arms"]])
    return trim(
        {
            "plan": PLAN,
            "bounds": {str(r): attainable(l, rates, r) for r in [0, 1, 2, 3]},
            "auto": attainable(np.array(auto)[2:], rates, 0),
            "reverse": {
                k: [reverse(x, l[i], s[i], rates[0], m) for m in (keep, no_six)]
                for i, k in enumerate(["BJ", "MRC5"])
            },
            "selected": spots,
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    dst = HERE / "audit.json"
    if a.write and not a.folder:
        p.error("source folder required")
    dots = selected(a.folder) if a.folder else json.loads(dst.read_text())["selected"]
    result = run(
        json.loads((HERE / "profiles.json").read_text()),
        json.loads((HERE / "robust.json").read_text())["chart"]["automated"],
        dots,
    )
    s = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if a.write:
        dst.write_text(s)
    if s != dst.read_text():
        raise ValueError("changed results")
    print("Chart sensitivity reproduced")
