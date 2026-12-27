"""Reconstruct aggregate measurements from published figures and overall tables."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = {
    "twin.csv": (
        "https://zenodo.org/records/3929510/files/empirical%20data.csv",
        "1c645d89ee6b4cb4a62b97d3c94656c62bc3f3371723ee8bc1b4a40cf697ba19",
    ),
    "3604590.xml": (
        "3604590.1",
        "bb85385bf06d9c197c064d09b8331bfe0398f0022848f6c764f4b788d472f537",
    ),
    "main.pdf": (
        "10265151.1",
        "c7cccf83cf5bcb3a38b84d788c1c350de468526bdfbb875ed79ab2d2d4f4a6b8",
    ),
    "yr.pdf": (
        "5676791.1",
        "acc4b630a4282158be82157e7bee24c2c011d99e9b4ecfa34eedae40cfe4b6ba",
    ),
    "9574912.xml": (
        "9574912.1",
        "8dbdf559cf2e1b8816e00d962cf4441419ca8b91601e7f4e68609222cd74b496",
    ),
    "10748793.xml": (
        "10748793.319",
        "4a1a78e04314164a097af4d5db4e164d9c49334dc86a3224e6a15a3da5932696",
    ),
}


def fetch(folder, download=False):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (key, digest) in FILES.items():
        p = folder / name
        if p.resolve().parent != folder.resolve():
            raise ValueError("Path outside cache")
        if download and not p.exists():
            url = (
                key
                if key.startswith("https://")
                else f"https://pmc-oa-opendata.s3.amazonaws.com/PMC{key}/PMC{key}{p.suffix}"
            )
            with urlopen(url, timeout=120) as r:
                raw = r.read()
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Source changed: {name}")
            p.write_bytes(raw)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {name}")


def figure(folder):
    from io import BytesIO

    import pymupdf
    from PIL import Image

    with pymupdf.open(folder / "main.pdf") as doc:
        blob = doc.extract_image(174)
        with Image.open(BytesIO(blob["image"])) as im:
            rgb = np.asarray(im.convert("RGB"))
    if rgb.shape != (785, 1157, 3):
        raise ValueError("Expected Figure 4")
    return rgb[:676, 134:].astype(np.int32)


def density(image, tolerance=45):
    """Axis origin 134,676. Tick spacings 301 pixels per 5 kb and 615 per 0.2."""
    x = np.arange(image.shape[1])
    curves = []
    checks = []
    for col in ((0, 255, 0), (0, 100, 0), (0, 0, 255), (255, 0, 0)):
        hit = (
            np.sum((image - np.array(col, dtype=np.int32)) ** 2, axis=2) < tolerance**2
        )
        at = np.flatnonzero(hit.any(0))
        if len(at) < 500:
            raise ValueError("Insufficient visible trace")
        y = np.array([np.median(np.flatnonzero(hit[:, j])) for j in at])
        heights = np.interp(x, np.r_[0, at, x[-1]], np.r_[0, 676 - y, 0]) / 3075
        integral = heights.sum() / 60.2
        checks.append(
            {
                "visible": len(at),
                "area": float(integral),
                "max_gap_px": int(np.diff(np.r_[0, at, x[-1]]).max()),
            }
        )
        curves.append(heights / heights.sum())
    return x / 60.2, np.array(curves), checks


def path(items):
    result = [items[0][1]]
    for kind, *points in items:
        if kind == "l":
            result.append(points[-1])
        elif kind == "c":
            a, b, c, d = points
            for t in np.arange(1, 21) / 20:
                result.append(
                    a * float((1 - t) ** 3)
                    + b * float(3 * (1 - t) ** 2 * t)
                    + c * float(3 * (1 - t) * t * t)
                    + d * float(t**3)
                )
        else:
            raise ValueError("Unexpected PDF primitive")
    return np.array([[v.x, v.y] for v in result]).T


def annual(folder):
    import pymupdf

    with pymupdf.open(folder / "yr.pdf") as doc:
        shapes = doc[7].get_drawings()
    (curve,) = [d for d in shapes if d["color"] == (1, 0, 0) and len(d["items"]) == 81]
    x, y = path(curve["items"])
    if np.any(np.diff(x) < 0):
        raise ValueError("Nonmonotone threshold axis")
    axis = (x - 182.791) * 20 / (283.64 - 182.791)
    change = (250.782 - y) * 0.02 / (268.333 - 250.782)

    def level(lo, hi):
        (line,) = [
            d
            for d in shapes
            if 182 < d["rect"].x0 < 193
            and lo < d["rect"].y0 < hi
            and d["rect"].width > 10
            and d["rect"].height < 0.01
        ]
        return line["rect"].y0

    loss = (106.927 - level(98, 101)) / 39.471
    se = (level(104, 106) - level(92, 95)) / (2 * 39.471)
    return axis, change, loss, se


def row(t):
    return [" ".join("".join(c.itertext()).split()) for c in t]


def tables(folder):
    t = ElementTree.parse(folder / "9574912.xml").findall(".//table-wrap")[1]
    m, f = [row(t.findall(".//tr")[j]) for j in (3, 5)]
    if m[:2] != ["TeSLAmTL (kb)", "75"] or f[:2] != ["TeSLA3kb (%)", "75"]:
        raise ValueError("Unexpected HCT data")

    def value(s):
        return float(s.split()[0])

    a, b = map(value, m[2:])
    hct = (a, b, [3.0], [(value(f[3]) - value(f[2])) / 100])
    t = ElementTree.parse(folder / "10748793.xml").find(".//table-wrap")
    start, end = map(row, t.findall(".//tr")[1:3])
    if start[:2] != ["Controls", "22"] or end[:2] != ["TBD clinically affected", "18"]:
        raise ValueError("Unexpected TBD data")
    contrast = (
        value(start[5]),
        value(end[5]),
        [3.0, 1.6],
        [(value(end[j]) - value(start[k])) / 100 for j, k in [(7, 9), (8, 11)]],
    )
    return {"transplant": hct, "disorder": contrast}


def load(folder, download=False):
    fetch(folder, download)
    return figure(folder), annual(folder), tables(folder)


def technical(folder, trace=False):
    import pymupdf

    with pymupdf.open(folder / "yr.pdf") as doc:
        shapes = doc[7].get_drawings()

    def markers(center):
        points = np.array(
            [
                (106.927 - (d["rect"].y0 + d["rect"].y1) / 2) / 39.471
                for d in shapes
                if abs(d["rect"].x0 - center) < 13
                and 70 < d["rect"].y0 < 144
                and 2 < d["rect"].width < 6
                and d["rect"].height > 1
            ]
        )
        if len(points) != 15:
            raise ValueError("Marker count drift")
        return np.sort(points)

    (line,) = [
        d
        for d in shapes
        if d["color"] == (1, 0, 0)
        and len(d["items"]) == 44
        and 350 < d["rect"].x0 < 360
    ]
    x, y = path(line["items"])
    dx = np.diff(x) * 20 / (444.591 - 343.742)
    z = (250.697 - y) * 0.02 / (268.247 - 250.697)
    if trace:
        return (x - 343.742) * 20 / (444.591 - 343.742), z
    return markers(195.25), markers(356.65), float(np.sum(dx * (z[:-1] + z[1:]) / 2))


def twins(folder):
    doc = ElementTree.parse(folder / "3604590.xml")
    tbl = doc.findall(".//table-wrap")[3]

    def extract(i):
        rows = [row(tbl.findall(".//tr")[j]) for j in [i, i + 2, i + 1]]
        if [a[0] for a in rows] != ["mTRFL", "mTRFL25", "mTRFL50"]:
            raise ValueError("Endpoint mismatch")

        def mag(v):
            return float(v.replace("−", ""))

        return np.array(
            [
                [
                    mag(s[1]),
                    mag(s[3]),
                    0.5 * 10 ** (-len(s[3].split(".")[-1])),
                    *sorted(map(mag, s[5].split(" to "))),
                ]
                for s in rows
            ]
        )

    return np.stack([extract(3), extract(8)])


def pairs(folder):
    import csv

    results = {}
    with (folder / "twin.csv").open(newline="") as f:
        for rec in csv.DictReader(f):
            visits = results.setdefault(rec["Person"], {})
            if rec["Time"] in visits:
                raise ValueError("Repeated visit")
            visits[rec["Time"]] = [float(rec[k]) for k in ("qPCR", "TRF.Mean")]
    if len(results) != 20 or any(set(x) != {"1", "2"} for x in results.values()):
        raise ValueError("Incomplete series")
    obs = np.array([[x["1"], x["2"]] for x in results.values()])
    if not np.isfinite(obs).all() or obs.min() <= 0:
        raise ValueError("Unexpected measurements")
    return obs
