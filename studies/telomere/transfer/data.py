"""Read numeric observations from published figures and tables without mixing donors."""

import hashlib
from collections import Counter
from urllib.request import urlretrieve

import numpy as np

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "adipose.pdf": (
        "PMC4961112.1/PMC4961112.1.pdf",
        "c5d49422923079e32addd099912a4060019483669e29ac5a00c83b054b01367a",
    ),
    "FEB4-6-1054-g001.jpg": (
        "PMC5095143.1/FEB4-6-1054-g001.jpg",
        "04e20c1a42b5da6b662f7af63925bd790d92b838975c31f12554381dbb728698",
    ),
    "Fig2_HTML.jpg": (
        "PMC5674020.1/41598_2017_15155_Fig2_HTML.jpg",
        "8362704d26ae0584a29a740a74f0deee58cb71904381e62e82b853c28a2b95df",
    ),
    "MOESM1_ESM.xls": (
        "PMC5674020.1/41598_2017_15155_MOESM1_ESM.xls",
        "c4c6277ed0da8c86161e9d95a8ceeb7a1e7606e9c88bdec9ca7a783633217dbd",
    ),
    "u1.jpg": (
        "PMC5833785.1/41419_2017_32_Fig1_HTML.jpg",
        "c1bffbb35ee0999c9330ba76d239c405c8374c63394e19da32f22d65c4c35c37",
    ),
    "u2.jpg": (
        "PMC5833785.1/41419_2017_32_Fig2_HTML.jpg",
        "fca3f5c9f99a4b6f7be055a4487dc5aaac0b661bef782bc22c33560ee624ca3f",
    ),
    "m4.jpg": (
        "PMC12905334.1/41598_2026_37517_Fig4_HTML.jpg",
        "e6cf7c34789139230ef93e00ab1c96078c4eb665743e4d81cae292d171e46aba",
    ),
    "m5.jpg": (
        "PMC12905334.1/41598_2026_37517_Fig5_HTML.jpg",
        "40b2e1a9c3cfd77ef384bf31d8f841331d43d85803c8c013acb573245413ddaa",
    ),
    "a1.jpg": (
        "PMC4961112.1/ijsc-09-124f1.jpg",
        "d89ca0603056ee46d4437c87ff08d9a80f8002a62a3ac7fd3fc2aebe93186eb9",
    ),
}


def check(folder, download):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (suffix, h) in FILES.items():
        p = folder / name
        if download and not p.exists():
            urlretrieve(BASE + suffix, p)
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise ValueError("Unexpected file: " + name)


def mutation_counts(folder):
    from python_calamine import CalamineWorkbook

    book = CalamineWorkbook.from_path(str(folder / "MOESM1_ESM.xls"))
    snv, indel = [
        Counter(row[0] for row in book.get_sheet_by_name(k).to_python()[2:])
        for k in ("TableS2", "TablsS4")
    ]
    if (sum(snv.values()), sum(indel.values()), len(snv), len(indel)) != (
        4900,
        283,
        10,
        10,
    ):
        raise ValueError("Mutation counts changed")
    return {
        i: np.log1p(
            [[snv[f"C{i}_P{p}"], indel[f"MSC{i}-P{p}"]] for p in (1, 3, 5, 7, 9)]
        )
        for i in (1, 2)
    }


def kim17(counts, noise):
    # Pixel coordinates at odd passages. Scale factors cancel in log changes.
    ret = {}
    for i, t, g in [
        (1, [97, 57, 67, 77, 136], [188, 181, 161, 152, 40]),
        (2, [95, 79, 66, 97, 157], [187, 181, 172, 155, 141]),
    ]:
        ret[str(i)] = np.column_stack(
            [np.arange(1, 10, 2), 205 - noise(t), 1 / (205.5 - noise(g)), counts[i]]
        )
    return ret


def kim18(noise):
    # Figure 1d. Average the three PDT curves at P2-P8 before inversion.
    pdt = 338 - noise(
        [
            [326, 324, 322, 322, 317, 308, 248],
            [326, 323, 322, 321, 313, 280, 237],
            [326, 326, 323, 323, 322, 314, 278],
        ]
    ).mean(axis=0)
    return {
        "mean": np.column_stack(
            [
                np.arange(2, 9),
                586.5 - noise([539, 545, 545, 550, 555, 555, 567]),
                1 / pdt,
            ]
        )
    }


def legzdina(noise, weighted=False):
    # Table 2, odd passages only. Large cells, small cells, percent small, Fig 1B y in PDF points.
    # The P5 dot at 209.94 is CS-4. CS-1 follows the diamond at 228.06.
    table = {
        "1": (
            [1.17, 1.39, 1.29, 0.95, 0.86],
            [0.82, 0.84, 0.81, 0.80, 0.91],
            [2.6, 7, 10.9, 2, 3],
            [233.58, 228.06, 213.75, 219.54, 193.08],
        ),
        "2": (
            [1.21, 1.27, 1.10, 1.18],
            [0.96, 0.79, 0.4, 0.62],
            [2.1, 6.3, 7.3, 18.3],
            [233.55, 236.70, 218.25, 208.80],
        ),
        "3": (
            [1.21, 1.32, 1.34, 1.01, 1.01, 0.59],
            [0.90, 0.90, 0.81, 0.53, 0.57, 0.43],
            [3.9, 7, 14.7, 3.7, 3, 29.4],
            [233.55, 228.15, 232.62, 218.55, 223.26, 166.44],
        ),
        "6": (
            [1.36, 1.63, 1.32],
            [0.93, 1.07, 1.01],
            [2.7, 4.3, 5.5],
            [243.36, 220.74, 229.44],
        ),
        "8": (
            [1.40, 1.40, 1.32, 1.21, 1.09, 0.99],
            [0.90, 0.95, 0.87, 0.70, 0.69, 0.67],
            [3, 20.5, 32.6, 24.8, 24, 26.9],
            [236.37, 228.93, 223.05, 230.25, 232.53, 225.90],
        ),
    }
    ret = {}
    for name, (large, small, share, y) in table.items():
        f = np.array(share) / 100 if weighted else 0.0
        signal = np.array(large) * (1 - f) + np.array(small) * f
        ret[name] = np.column_stack(
            [
                np.arange(len(y)) * 2 + 3,
                signal,
                10 ** ((noise(y, 4 * 33.1 / 51) - 232.5) / 33.1),
            ]
        )
    return ret


def ardana(folder):
    """Read odd passage centers and row-specific color positions locally."""
    from PIL import Image

    a = np.asarray(Image.open(folder / "m4.jpg").convert("L"), float)
    heat = np.asarray(Image.open(folder / "m5.jpg").convert("RGB"), float)
    # Figure 5 order, with no P3 for 198. Use the printed scale below each row.
    names = ["310277", "238", "198", "164", "00227", "310264"]
    panels = [
        (87, 311, 67, 232),
        (88, 311, 299, 465),
        (90, 313, 522, 689),
        (379, 602, 68, 233),
        (381, 604, 299, 465),
        (384, 608, 522, 689),
    ]
    colors = []
    for y, bar, left, right in [
        (164, 215, 66, 786),
        (319, 371, 64, 784),
        (472, 524, 62, 781),
        (608, 660, 62, 781),
        (757, 808, 62, 781),
    ]:
        scale = heat[bar - 2 : bar + 3, left:right].mean(axis=0)
        row = []
        for x in (
            np.linspace(70 if y < 400 else 66, 779 if y < 400 else 775, 41)
            .round()
            .astype(int)
        ):
            rgb = np.median(heat[y - 10 : y + 11, x - 4 : x + 5], axis=(0, 1))
            distance = np.linalg.norm(scale - rgb, axis=1)
            row.append(1 - np.argmin(distance) / len(scale))
        colors.append(row)
    columns = np.array(colors).T
    out = {}
    offset = 0
    for name, (start, end, top, bottom) in zip(names, panels, strict=True):
        rows = []
        for p, x in zip(
            range(3, 16, 2), np.linspace(start, end, 7).round().astype(int), strict=True
        ):
            if p == 3 and name == "198":
                continue
            c = columns[offset]
            offset += 1
            # 164 has a transcript at P3, but its first visible T/S point is P4.
            if p == 3 and name == "164":
                continue
            centers = np.convolve(
                a[top + 2 : bottom - 2, x - 3 : x + 4].mean(axis=1),
                np.ones(7) / 7,
                "valid",
            )
            if min(centers) > 55:
                raise ValueError("Missing marker")
            rows.append([p, bottom - (top + 5 + np.argmin(centers)), *c])
        out[name] = np.array(rows)
    if offset != 41:
        raise ValueError("Expression columns changed")
    return out


def observations(folder, rng=None, weighted=False):
    def noise(y, limit=2):
        a = np.array(y, float)
        return a if rng is None else a + rng.uniform(-limit, limit, a.shape)

    return {
        "Kim17": kim17(mutation_counts(folder), noise),
        "Legzdina": legzdina(noise, weighted),
        "Kim18_mean": kim18(noise),
        "Ardana": ardana(folder),
    }
