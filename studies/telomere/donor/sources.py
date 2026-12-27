"""Read group curves and risk counts, never reconstruct individual histories."""

import hashlib
import re
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "paired.xml": (
        "PMC11930427.1/PMC11930427.1.xml",
        "14910dcc87dadcebe4f736380b71b39a72bc73ee23974c87fdb001a6b12eee82",
    ),
    "PMC12957556.1.pdf": (
        "PMC12957556.1/PMC12957556.1.pdf",
        "7c9c721a68f729f0206a9b076d5ee1eeb07c1a96d1ec9d7e41d86c9ee7ba1c96",
    ),
    "china.xml": (
        "PMC12957556.1/PMC12957556.1.xml",
        "2c29cb781f0784d26bfc5808b750da93ea9b25e86fc207a44b04f564e2090153",
    ),
    "us.xml": (
        "PMC5898974.1/PMC5898974.1.xml",
        "be1e5088ed19be08eb909e9ae2e6e0c7bc3a94c187fe31629ff0186e0b649b84",
    ),
}
# zero-based page, gridline for 0%, path of first survival curve, top of risk table
PANELS = {
    "os": [(8, 66, 77, 249), (8, 219, 228, 495), (5, 853, 864, 694)],
    "rfs": [(8, 121, 132, 249), (8, 264, 273, 495), (5, 1542, 1553, 694)],
}
SIZES = [[100, 298, 651], [63, 34, 56], [269, 780]]


def check(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Source digest mismatch " + path.name)


def verify(root, download=False):
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    for f, (url, sha) in FILES.items():
        path = root / f
        if download and not path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                temp = Path(tmp) / f
                with urllib.request.urlopen(BASE + url, timeout=90) as response:
                    temp.write_bytes(response.read())
                check(temp, sha)
                temp.replace(path)
        check(path, sha)


def read_panel(paths, words, grid, first, ylabel, sizes):
    bottom = paths[grid]["rect"].y0
    top = paths[grid + 4]["rect"].y0
    x = paths[grid + 5]["rect"].x0
    year = (paths[grid + 7]["rect"].x0 - x) / 2
    if not 25 < year < 46 or not 129 < bottom - top < 132:
        raise ValueError("Grid calibration")
    curves = []
    for j, n in enumerate(sizes):
        p = paths[first + j]
        if p["type"] != "s" or any(t[0] != "l" for t in p["items"]):
            raise ValueError("Not a step path")
        if j == 0 and p["color"][0] > 0.1:
            raise ValueError("Group order")
        points = np.array([[a.x, a.y, b.x, b.y] for _, a, b in p["items"]])
        if np.max(abs(points[1:, :2] - points[:-1, 2:])) > 1e-4:
            raise ValueError("Discontinuous curve")
        time = (points[:, 2] - x) / year
        before = 1 - (points[:, 1] - top) / (bottom - top)
        after = 1 - (points[:, 3] - top) / (bottom - top)
        if (
            abs(before[0] - 1) > 1e-5
            or abs(points[0, 0] - x) > 0.001
            or np.any(np.diff(time) < 0)
            or np.any(before < after)
            or np.any(after <= 0)
            or np.any((before != after) & (points[:, 0] != points[:, 2]))
        ):
            raise ValueError("Not nonincreasing survival")
        row = ylabel + (15.5 if len(sizes) == 2 else 10.5) * j
        counts = []
        for a in range(3):
            digits = sorted(
                (w[0], w[4])
                for w in words
                if abs((w[0] + w[2]) / 2 - x - year * a) < 6
                and abs(w[1] - row) < 2
                and w[4].isdigit()
            )
            counts.append(int("".join(q for _, q in digits)))
        if counts[0] != n or not n >= counts[1] >= counts[2] > 0:
            raise ValueError("Risk table mismatch")
        keep = before > after
        curves.append((time[keep], after[keep], counts))
    return curves


def hazard(root):
    def row(f, k, key):
        table = list(ET.parse(root / f).iter("table-wrap"))[k]
        for tr in table.iter("tr"):
            cols = ["".join(i.itertext()).strip() for i in tr]
            if cols[0] == key:
                return [
                    [float(a) for a in re.findall(r"\d+\.\d+", word)[:3]]
                    for word in cols[1:]
                ]
        raise ValueError("Missing hazard ratios")

    return [row("china.xml", 1, "Long LTL")[1], *row("us.xml", 2, "OS")]


def load(root, download=False):
    import pymupdf

    verify(root, download)
    with pymupdf.open(root / "PMC12957556.1.pdf") as doc:
        pages = {i: (doc[i].get_drawings(), doc[i].get_text("words")) for i in (5, 8)}
        data = {
            k: [
                read_panel(*pages[i], grid, first, row, SIZES[j])
                for j, (i, grid, first, row) in enumerate(spec)
            ]
            for k, spec in PANELS.items()
        }
    paragraphs = [
        "".join(p.itertext()) for p in ET.parse(root / "paired.xml").iter("p")
    ]
    (paragraph,) = [p for p in paragraphs if "We next examined the effect of LTL" in p]
    paired = re.findall(r"(\d+\.\d+)% vs (\d+\.\d+)%", paragraph)
    if len(paired) != 3:
        raise ValueError("Unexpected adjusted comparison")
    return data, hazard(root), np.array(paired[-2:], float)
