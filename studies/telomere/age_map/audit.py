"""Cross-check the printed age estimates without accessing individual records."""

import argparse
import json
import logging
from pathlib import Path
from statistics import NormalDist

import numpy as np

from studies.telomere.inheritance.evaluate import clean

from .sources import ARMS, BOOK, FILES, HERE, JAIN, table, verify

# Top to bottom, Figure 6a. Arm labels are drawn paths in this release.
ORDER = [
    "3q",
    "16q",
    "9p",
    "6p",
    "19q",
    "17p",
    "19p",
    "16p",
    "20p",
    "2q",
    "18p",
    "22q",
    "5q",
    "11p",
    "1p",
    "9q",
    "21q",
    "10q",
    "7p",
    "15q",
    "20q",
    "1q",
    "17q",
    "12p",
    "6q",
    "2p",
    "4p",
    "13q",
    "8q",
    "12q",
    "10p",
    "7q",
    "11q",
    "3p",
    "4q",
    "5p",
    "8p",
    "14q",
    "18q",
]


# Printed group sizes are also legible, independent checks on the transcription.
COUNTS = [
    781,
    581,
    992,
    469,
    653,
    1305,
    850,
    974,
    1031,
    545,
    1069,
    915,
    674,
    943,
    1056,
    1015,
    595,
    856,
    828,
    382,
    707,
    1023,
    1165,
    636,
    848,
    928,
    723,
    846,
    977,
    857,
    686,
    893,
    988,
    769,
    471,
    801,
    638,
    768,
    866,
]


def plotted(path):
    import pypdf

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    page = pypdf.PdfReader(path).pages[8]
    if "Fig. 6 | Age" not in page.extract_text():
        raise ValueError("Expected Figure 6 on page 9")
    ops = page.get_contents().operations

    def arg(i, kind):
        values, cmd = ops[i]
        if cmd != kind:
            raise ValueError("Unexpected vector drawing")
        return np.array(values, float)

    # Tick positions run from -40 to 0 in steps of ten. Translations accumulate.
    ticks = np.cumsum([arg(i, b"cm")[4] for i in range(16000, 16173, 4)])
    # The first 39 translations are y-axis tick marks.
    ticks = ticks[-5:]
    unit = (ticks[-1] - ticks[0]) / 40
    if (
        not np.allclose(np.diff(ticks), 10 * unit, atol=0.003)
        or abs(ticks[-1] - 234.277) > 0.01
    ):
        raise ValueError("Tick spacing changed")
    indices = range(4097, 4253, 4)
    xy = np.cumsum([arg(i, b"cm")[4:] for i in indices], axis=0)
    lengths = np.array([arg(i + 2, b"l")[0] for i in indices])
    centers = xy[:, 0] + lengths / 2
    dots = [i for i in range(4256, 4959) if ops[i][1] == b"cm"]
    dots = np.array(
        [[arg(i, b"cm")[4] + arg(i + 3, b"c")[4] / 2, arg(i, b"cm")[5]] for i in dots]
    )
    if not all(
        np.allclose(dots[k::2], np.c_[centers, xy[:, 1]], atol=0.006) for k in (0, 1)
    ):
        raise ValueError("Plot points and bar centers disagree")
    rows = np.c_[(centers - ticks[-1]) / unit, lengths / (2 * unit)][
        np.argsort(-xy[:, 1])
    ]
    return rows[[ORDER.index(k[3:]) for k in ARMS]]


def critical(df):
    # Cornish-Fisher expansion for Student t, df >= 380.
    z = NormalDist().inv_cdf(0.975)
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def audit(folder):
    root = verify(folder, False, {k: FILES[k] for k in [JAIN, BOOK]})
    a, b, c = [table(root / BOOK, i) for i in (5, 6, 7)]

    def duplicates(start):
        x, y, z = (
            a[:, start : start + 3],
            b[:, start : start + 3],
            c[:, start + 1 : start + 4],
        )
        return int(((x == y) & (x == z)).all(axis=1).sum())

    n, r = c[:, :2].T
    if [n[ARMS.index("chr" + a)] for a in ORDER] != COUNTS:
        raise ValueError("Figure counts differ from table")
    t = r * np.sqrt((n - 2) / (1 - r * r))
    slopes, half = plotted(root / JAIN).T
    factor = half * t / slopes
    distance = abs(factor - critical(n - 2))
    return {
        "arms": len(c),
        "printed_n_matches": len(COUNTS),
        "by_end": {
            arm[3:]: {
                "n": int(n[i]),
                "figure_beta": round(slopes[i], 2),
                "figure_half_width": round(half[i], 2),
                "implied_t": round(t[i], 3),
                "printed_t": round(c[i, 2] / c[i, 3], 3),
            }
            for i, arm in enumerate(ARMS)
        },
        "n_range": [int(n.min()), int(n.max())],
        "identical_unadjusted_triples": duplicates(1),
        "identical_adjusted_triples": [duplicates(i) for i in [4, 7, 10]],
        "unadjusted_t_within_1_percent": int(
            np.isclose(c[:, 2] / c[:, 3], t, rtol=0.01).sum()
        ),
        "sign_disagreement": int((c[:, 2] * r < 0).sum()),
        "figure_critical_max_error": distance.max(),
        "figure_within_0.002": int(sum(distance < 0.002)),
        "figure_vs_fixed_mean_absolute_difference": abs(slopes - c[:, 5]).mean(),
        "figure_vs_fixed_r": np.corrcoef(slopes, c[:, 5])[0, 1],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = json.dumps(clean(audit(args.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "audit.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Audit changed")
        print("Age-table checks match.")
    else:
        path.write_text(text)
