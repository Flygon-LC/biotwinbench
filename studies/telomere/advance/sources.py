"""Read aggregate publication graphics in memory, without exporting case records."""

import itertools
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9367055.1/PMC9367055.1.pdf"
PIN = "166192d62c2bf62b0df9fdadf6282e0272e8f94fe2726165272dbd528158ad98"


def verify(folder, download=False, name="article.pdf", url=URL, pin=PIN):
    f = Path(folder) / name
    if f.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use a private cache outside the checkout")
    if not f.exists() and download:
        f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as r:
            data = r.read(7000000)
        if sha256(data).hexdigest() != pin:
            raise ValueError("Unexpected source")
        with f.open("xb") as w:
            w.write(data)
    if sha256(f.read_bytes()).hexdigest() != pin:
        raise ValueError("PDF changed")
    return f


def image(path, page):
    import pymupdf

    with pymupdf.open(path) as d:
        images = d[page].get_images()
        if len(images) != 1:
            raise ValueError("Check published graphics")
        x = pymupdf.Pixmap(d, images[0][0])
        return np.frombuffer(x.samples, np.uint8).reshape(x.height, x.width, 3)


# Chart coordinates only. Direction must also agree with the printed arrowhead.
NODES = [
    (236, 359),
    (397, 520),
    (560, 683),
    (723, 846),
    (884, 1019),
    (1057, 1180),
    (1219, 1354),
    (1395, 1520),
    (1559, 1694),
]
PATHS = [
    (1543, [2, 5, 6]),
    (1582, [7, 6]),
    (1603, [7, 6, 5]),
    (1623, [7, 6, 5]),
    (1643, [7, 6]),
    (1682, [4, 5]),
    *[
        (y, [6, 5])
        for y in (1722, 1742, 1762, 1783, 1803, 1823, 1843, 1863, 1883, 1904, 1924)
    ],
    (1762, [0, 3]),
    (1783, [0, 3]),
    *[(y, [i, i + 1]) for y in (1823, 1843, 1863) for i in (0, 2)],
    *[(y, [8, 7]) for y in (1843, 1863, 1883, 1904, 1924)],
    (1904, [1, 2]),
    (1924, [1, 2]),
    (1924, [3, 4]),
    (2019, [2, 1]),
    (2039, [2, 1]),
    *[(y, [4, 3]) for y in (2019, 2039, 2059, 2079)],
    *[(y, [5, 6]) for y in (2019, 2039, 2059, 2079, 2099, 2120, 2140, 2160, 2180)],
    (2200, [6, 5, 2]),
    (2019, [7, 8]),
    (2039, [7, 8]),
    (2059, [7, 8]),
    (2079, [1, 0]),
    (2120, [3, 0]),
    (2140, [3, 0]),
    (2160, [3, 0]),
    (2240, [5, 4]),
    *[(y, [6, 7]) for y in (2240, 2260, 2280, 2300, 2320, 2360)],
    (2340, [6, 7, 8]),
]
# Positive tests as bits. 1 = ALT, 2 = telomerase.
STATES = (0, 1, 1, 3, 3, 2, 2, 0, 0)
PALETTE = np.array(
    [
        [20, 20, 248],
        [0, 255, 255],
        [255, 155, 48],
        [255, 158, 205],
        [102, 102, 160],
        [210, 240, 255],
    ]
)


def check_arrow(a, y, j, k):
    left, right = NODES[min(j, k)][1], NODES[max(j, k)][0]
    v = (a[y - 8 : y + 9, left + 2 : right - 1].min(2) < 150).sum(0)
    if k < j:
        v = v[::-1]
    if len(v) < 20 or max(v[-12:]) <= max(v[:12]) or np.median(v) < 4:
        raise ValueError("Uncertain time direction")


def read_node(a, y, i, shift=0):
    l, r = NODES[i]
    band = a[y - 7 + shift : y + 7 + shift]
    rgb = np.median(band[:, l + 2 : l + 37], axis=(0, 1))
    distance = np.linalg.norm(PALETTE - rgb, axis=1)
    if min(distance) > 65:
        raise ValueError("Unclear histology")
    intensity = np.array([np.median(band[:, u + 5 : u + 36]) for u in [r - 82, r - 41]])
    if np.any((intensity > 40) & (intensity < 210)):
        raise ValueError("Check marker")
    return int(np.argmin(distance)), int(intensity[0] < 128) + 2 * int(
        intensity[1] < 128
    )


def longitudinal(a, shift=0):
    if a.shape != (2482, 1771, 3):
        raise ValueError("Figure 4 size")
    used = set()
    changes = 0
    rows = []
    for y, chain in PATHS:
        for i in chain:
            if (y, i) in used:
                raise ValueError("Reused observation")
            used.add((y, i))
        for j, k in itertools.pairwise(chain):
            check_arrow(a, y, j, k)
        first = read_node(a, y, chain[0], shift)
        changes += any(read_node(a, y, k, shift)[1] != first[1] for k in chain[1:])
        rows.append(
            [*first, STATES[chain[0]], STATES[chain[1]], STATES[chain[-1]], len(chain)]
        )
    data = np.array(rows)
    if (
        len(used) != 133
        or len(rows) != 64
        or changes != 4
        or sum(data[:, 2] == data[:, 4]) != 37
        or sum(data[:, 5] == 3) != 5
    ):
        raise ValueError("Trajectory check failed")
    return data


def diagnostic(a, shift=0, offset=0, cut=237):
    if a.shape != (2430, 1675, 3):
        raise ValueError("Figure 1 size")
    x = (212 + shift + (np.arange(412) + 0.5) * 1104 / 412).astype(int)
    colors = np.array([[217, 217, 217], [35, 62, 150], [237, 28, 36], [0, 0, 0]])
    state = np.argmin(((a[688, x, None] - colors) ** 2).sum(axis=2), axis=1)
    if not shift and list(np.bincount(state)) != [160, 64, 149, 39]:
        raise ValueError("State totals")
    xp = (212 + shift + offset + (np.arange(412) + 0.5) * 1104 / 412).astype(int)
    flag = np.array([a[y, xp].mean(axis=1) for y in (997, 910)])
    complete = (flag < cut).all(axis=0)
    marker = np.array([1, 2]) @ (flag < 108)
    return np.bincount(4 * marker[complete] + state[complete], minlength=16).reshape(
        4, 4
    )
