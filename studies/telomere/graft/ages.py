"""Partial identification of two-age regression error, using only aggregate information."""

import argparse
import json
from io import BytesIO
from itertools import product
from math import sqrt
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from studies.telomere.recovery.evaluate import clean
from studies.telomere.tissues.sources import verify

from .early import study
from .evaluate import HERE

FILE = {
    "bmt-ages.docx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9574912.1/DataSheet_1.docx",
        "80e4daf56c0d3dea9d5ab37de4e07a068e60a8435ecb7090943d317d8ea95192",
    )
}


def figure(folder, download=False):
    from PIL import Image

    folder = verify(folder, download, FILE)
    with (
        ZipFile(folder / "bmt-ages.docx") as doc,
        Image.open(BytesIO(doc.read("word/media/image2.jpeg"))) as image,
    ):
        return np.array(image.convert("RGB"))


def visible(image):
    if image.shape != (878, 1222, 3):
        raise ValueError("Check calibration")
    r, g, b = image.transpose(2, 0, 1)
    groups = []
    for color in [
        (r > 200) & (b < 170) & (g > 65) & (g < 170),
        (b > 195) & (r < 150) & (g > 40) & (g < 150),
    ]:
        ii = np.pad(color, ((1, 0), (1, 0))).cumsum(1).cumsum(0)
        s = np.pad(ii[13:, 13:] + ii[:-13, :-13] - ii[:-13, 13:] - ii[13:, :-13], 6)
        marks = []
        for y, x in sorted(np.argwhere(s >= 93).tolist(), key=lambda p: -s[tuple(p)]):
            if (
                y > 221
                and x > 260
                and all(np.hypot(x - a, y - b) >= 29 for a, b in marks)
            ):
                marks.append((x, y))
        # Retain only recipient ages. Neither TL nor pairing to the main figure is needed.
        groups.append(np.array([(665 - y) * 80 / 458 for _, y in marks]))
    return groups


def within(z, n, uncertainty, step=0.1):
    """Enclose the within-group sum of squares over bins of possible means."""
    if not 0 < len(z) < n or uncertainty < 0 or step <= 0:
        raise ValueError("Check plot markers")
    missing = n - len(z)
    lo = (sum(z - uncertainty) + missing * 2) / n
    hi = (sum(z + uncertainty) + missing * 75) / n
    m = np.arange(lo, hi + step, step)
    w = np.maximum(0, abs(z - m[:, None]) - uncertainty - step)
    # Hidden centered readings must sum to minus the sum in the visible set.
    k = (
        np.maximum(0, abs(z.sum() - len(z) * m) - len(z) * (uncertainty + step)) ** 2
        / missing
    )
    return m, (w * w).sum(1) + k


def age_bounds(groups, uncertainty, step=0.1):
    (p, x), (q, y) = [
        within(g, n, uncertainty, step) for g, n in zip(groups, [45, 30], strict=True)
    ]
    between = 18 * (abs(p[:, None] - q) + 2 * step) ** 2
    total = between + x[:, None] + y
    if total.min() <= 0:
        raise ValueError("No variation")
    # Nonnegative within-group correlations. Cauchy on the three orthogonal pieces.
    lower = -sqrt(np.max(between / total))
    upper = max(
        0.835, sqrt(np.max((between + 0.065**2 * x[:, None] + 0.835**2 * y) / total))
    )
    return lower, upper


def worst_r2(bounds, a, b):
    # Signs from the regression lines in Lai Fig 1. Convex in each coordinate.
    if not -1 < bounds[0] <= bounds[1] < 1:
        raise ValueError("Invalid correlation range")
    return min(
        1,
        max(
            (x * x + y * y - 2 * t * x * y) / (1 - t * t)
            for t, x, y in product(
                bounds, [a - 0.005, a + 0.005], [b - 0.005, b + 0.005]
            )
        ),
    )


def audit(image):
    groups = visible(image)
    low, high = age_bounds(groups, 3.0)
    results = {"visible": [len(g) for g in groups], "age_correlation": [low, high]}
    for assay, sd, a, b in [("SB", 0.7, -0.50, -0.16), ("TeSLA", 0.4, -0.42, -0.13)]:
        ceiling = worst_r2((low, high), a, b)
        floor = sqrt((1 - ceiling) * 74 / 75) * (sd - 0.05)
        model = study()[assay]["display_bounds"][1]
        results[assay] = {
            "r2_ceiling": ceiling,
            "rmse_floor": floor,
            "min_gain": 100 * (1 - (model / floor) ** 2),
        }
    # A different marker could be spurious in either group. Drop one at a time.
    cases = [
        age_bounds(
            [np.delete(a, k) if i == j else a for j, a in enumerate(groups)],
            3.0,
            step=0.25,
        )
        for i, z in enumerate(groups)
        for k in range(len(z))
    ]
    wider = min(t[0] for t in cases), max(t[1] for t in cases)
    ceiling = worst_r2(wider, -0.50, -0.16)
    results["delete_one"] = {
        "age_correlation": list(wider),
        "SB_floor": sqrt((1 - ceiling) * 74 / 75) * 0.65,
    }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = (
        json.dumps(clean(audit(figure(args.folder, args.download))), indent=2) + "\n"
    )
    out = HERE / "ages.json"
    if args.check:
        if result != out.read_text():
            raise SystemExit("Two-age control mismatch")
        print("Two-age control matches.")
    else:
        out.write_text(result)
