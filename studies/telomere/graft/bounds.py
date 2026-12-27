"""Post-score nonparametric age benchmark from an open printed scatter plot."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from studies.telomere.recovery.evaluate import clean
from studies.telomere.tissues.sources import verify

from .early import study
from .evaluate import HERE

FILE = {
    "bmt-figures.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9574912.1/PMC9574912.1.pdf",
        "d104ddd9b3086fcf9e9ac45d2e43fddecb5538233eddbb844631cb84862e78a9",
    )
}


def figure(folder, download=False):
    from PIL import Image
    from pypdf import PdfReader

    folder = verify(folder, download, FILE)
    page = PdfReader(folder / "bmt-figures.pdf").pages[4]
    data = page.images[0].data
    if (
        sha256(data).hexdigest()
        != "0f0a05b3b1cfea010739689bd086387994614aa9f495b81f8f434df3f19f40bd"
    ):
        raise ValueError("Check panel positions")
    with Image.open(BytesIO(data)) as im:
        return np.array(im.convert("RGB"))


def marks(im):
    """Centers of high-density orange areas in a single Lai Figure 1 panel."""
    r, g, b = np.asarray(im, dtype=int).transpose(2, 0, 1)
    orange = (r > 220) & (g > 120) & (g < 195) & (b < 125) & (b > 25)
    ii = np.pad(orange, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def window(k):
        n = 2 * k + 1
        return np.pad(ii[n:, n:] + ii[:-n, :-n] - ii[:-n, n:] - ii[n:, :-n], k)

    density = window(4)
    cand = np.argwhere((density >= 65) & (window(2) >= 22))
    chosen = []
    for y, x in sorted(cand.tolist(), key=lambda v: -density[tuple(v)]):
        if all((x - a) ** 2 + (y - b) ** 2 >= 26**2 for a, b in chosen):
            chosen.append((x, y))
    return np.asarray(chosen)


def constraints(points, tol, pixels=86):
    """Each row of A enforces e_i - e_j >= d_ij on prediction residuals."""
    pts = np.asarray(points, float)
    if (
        pts.ndim != 2
        or pts.shape[1] != 2
        or not np.isfinite(pts).all()
        or tol < 0
        or pixels <= 0
    ):
        raise ValueError("Invalid graph")
    x, y = pts.T
    if np.any(np.triu(np.hypot(x[:, None] - x, y[:, None] - y) <= 2 * tol, 1)):
        raise ValueError("Marker disks overlap")
    i, j = np.where(
        (x[None, :] - x[:, None] > 2 * tol) & (y[:, None] - y[None, :] > 2 * tol)
    )
    return i, j, (y[i] - y[j] - 2 * tol) / pixels


def lower_bound(points, tol, pixels=86):
    """Dual certificate. Any nonnegative weights work, optimality unnecessary."""
    left, right, d = constraints(points, tol, pixels)
    weights = np.zeros(len(left))
    coeff = np.zeros(len(points))
    for _ in range(60):
        for k, (i, j) in enumerate(zip(left, right, strict=True)):
            change = max(-weights[k], (d[k] - coeff[i] + coeff[j]) / 2)
            weights[k] += change
            coeff[i] += change
            coeff[j] -= change
    # Drop every incident row to tolerate an arbitrary false-positive mark.
    keep = np.arange(len(points) + 1)[:, None]
    w = weights * ((keep != left) & (keep != right))
    a = np.eye(len(points))[left] - np.eye(len(points))[right]
    norm = np.sum((w @ a) ** 2, axis=1)
    value = np.divide((w @ d) ** 2, norm, out=np.zeros_like(norm), where=norm > 0)
    return float(value[-1]), float(min(value))


def audit(image):
    result = {}
    upper = study()["SB"]["display_bounds"][1]
    for name, x in [("donor", 985), ("recipient", 1839)]:
        points = marks(image[:520, x : x + 720])
        if not 1 < len(points) <= 75:
            raise ValueError("Check mark extraction")
        cases = {}
        for t in (6, 9, 11, 12):
            a, b = lower_bound(points, t)
            cases[str(t)] = {
                "rmse_floor": np.sqrt(a / 75),
                "remove_any_one_floor": np.sqrt(b / 75),
                "min_gain": 100 * (1 - 75 * upper**2 / a),
            }
        result[name] = {"visible": len(points), "tolerance_px": cases}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (
        json.dumps(
            clean(audit(figure(args.folder, args.download))), indent=2, allow_nan=False
        )
        + "\n"
    )
    out = HERE / "bounds.json"
    if args.check:
        if result != out.read_text():
            raise SystemExit("Age curve bound mismatch")
        print("Age curve bounds match.")
    else:
        out.write_text(result)
