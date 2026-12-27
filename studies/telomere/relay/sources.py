"""Reconstruct published marks in memory. Export only aggregate diagnostics."""

import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from pypdf import PdfReader

CDN = "https://ars.els-cdn.com/content/image/1-s2.0-S1083879115002505-"
FILES = {
    "not.jpg": (
        "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/d726/28384/4046c260b4aa/pq2573401003.jpg",
        "3c3d7db0515753db1d44451277cb581c2a919764364ecf9de9d8db1490f53830",
    ),
    "liver.xml": (
        "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0093749&type=manuscript",
        "2871e7071677e8ed4ad0f4856e852b2d14ea977e7e597affe7e695b89885d563",
    ),
    "gr1_lrg.jpg": (
        CDN + "gr1_lrg.jpg",
        "2789765901c7443ca71b57cc1150906dc6b31328fcc417602a6c478e87cd89a1",
    ),
    "gr1.jpg": (
        CDN + "gr1.jpg",
        "0ad0e1118334dc30616f649f00a5a127655ea53945947983dec5655748549b49",
    ),
    "swiss.pdf": (
        "https://www.blutspendezurich.ch/fileadmin/downloads/Wissenschaft/Publikationen/2020/2020_BoettcherWilkSinger_et_al_Blood_2020.pdf",
        "33896cc2b1f3c680bf67afbc2792bdd1dc8816c27215c6dce67e7a13cad30484",
    ),
    "hct-pairs.pdf": (
        "https://haematologica.org/article/download/14602/81285",
        "fd0204535dd6b5b4ae2115d5b68e02e8ccc95b463109c4beb592e957abf63a21",
    ),
}


def verify(folder, download=False, files=FILES):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Cache must be outside the checkout")
    if download:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("Use a private, mode 0700 cache directory")
    for name, (url, expected) in files.items():
        path = root / name
        if path.is_symlink():
            raise ValueError("Cache entry is a symlink")
        if not path.exists() and download:
            with urlopen(
                Request(
                    url,
                    headers={
                        "User-Agent": "BioTwinBench public research replay (+https://github.com/Flygon-LC/biotwinbench)"
                    },
                ),
                timeout=90,
            ) as response:
                content = response.read(12000000)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Download changed for {name}")
            with NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cache checksum mismatch for {name}")
    return root


def cord(path):
    """Read tops on median-width swaths, ignoring thin black uncertainty whiskers."""
    with Image.open(path) as image:
        if image.size not in {(2333, 3790), (527, 856)}:
            raise ValueError("Unknown bar chart geometry")
        k = image.height / 3790
        pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    rows = []
    dose = []
    # Pixel edges at the zero grid, then 99.4 px per 2.5 kb in large rendering.
    for base in [586, 1254, 1921]:
        start, stop = round(k * (base - 580)), round(k * base)
        for col in range(3):
            plus = []
            heights = []
            for i in range(6):
                center = k * (275 + 713.5 * col + 110 * i)
                # Scan at the centers of the six bars. Use red for the second one only.
                block = pixels[
                    start:stop, round(center - 32 * k) : round(center + 32 * k)
                ]
                r, g, b = block.transpose(2, 0, 1)
                color = (
                    ((r - g > 70) & (r - b > 70))
                    if i == 1
                    else ((g - r > 55) & (g - b > 20))
                )
                ys = np.flatnonzero(color.mean(1) > 0.50)
                if not len(ys):
                    heights.append(np.nan)
                    continue
                if len(ys) < 0.97 * (len(block) - ys[0]):
                    raise ValueError("Discontinuous bar")
                heights.append((base * k - start - ys[0]) / (39.76 * k))
                if i < 2:
                    marks = block[max(0, ys[0] - round(85 * k)) : ys[0] - round(4 * k)]
                    # The plus is wider than the horizontal cap of the error bar.
                    plus.append((marks.max(2) < 125).sum(1).max(initial=0) > 43 * k)
            if sum(plus) != 1 or len(plus) != 2:
                raise ValueError("Dose label ambiguity")
            dose.append(1 if plus[0] else -1)
            rows.append(heights)
    data = np.array(rows)
    if (
        np.isfinite(data).sum(0).tolist() != [9, 9, 9, 9, 7, 6]
        or sum(dose) != -1
        or np.nanmin(data) < 2
        or np.nanmax(data) > 14
    ):
        raise ValueError("Unexpected panel A")
    return data, np.array(dose)


def swiss(path):
    """Recover paired ordinates from vector connectors and check against squares."""
    ops = PdfReader(path).pages[8].get_contents().operations
    coordinates = []
    boxes = [[], []]
    for i, (args, op) in enumerate(ops):
        if op == b"l" and -34.003 < float(args[0]) < -34.0:
            if [p for _, p in ops[i - 2 : i + 8]] != [
                b"cm",
                b"m",
                b"l",
                b"c",
                b"c",
                b"l",
                b"c",
                b"c",
                b"f",
                b"Q",
            ]:
                raise ValueError("Unexpected connector")
            y = float(ops[i - 2][0][5])
            coordinates.append(
                [
                    y + (float(args[1]) + float(ops[i + 2][0][5])) / 2,
                    y + float(ops[i + 3][0][1]) / 2,
                ]
            )
        if op == b"re":
            x, y, w, h = map(float, args)
            if 631 < y < 709 and 98 < x < 160:
                n = round(h / w)
                boxes[int(x > 125)].extend(y + (j + 0.5) * h / n for j in range(n))
    points = np.asarray(coordinates)
    if points.shape != (42, 2) or [len(a) for a in boxes] != [42, 42]:
        raise ValueError("Incomplete vector data")
    discrepancy = np.abs(
        np.sort(points, axis=0) - np.sort(np.array(boxes).T, axis=0)
    ).max()
    if discrepancy > 0.003:
        raise ValueError("Marker/connector mismatch")
    return 2 * (points - 631.227) / (709.810 - 631.227), discrepancy


# Same printed table parser as studies.telomere.graft. Keep this replay standalone.
def parse(meta, measurements):
    people = re.findall(
        r"(\d+) (\d+) (\d+) (\d+) ([MF]) [A-Z]+ (?:Yes|No) (?:BM|PB) (\d+) (\d+) ([MF])",
        meta,
    )
    table = {p[0]: p[1:] for p in people}
    pattern = r"(?<![\d.])(\d+)([DR]?) (D age|\d+) ((?:(?:[0-9]+(?:\.\d+)? ){2}(?:VL|N|H|L) ){5})"
    rows = re.findall(pattern, measurements.split("Supplemental Table 2.")[0] + " ")
    if (
        len(people) != 30
        or len(table) != 30
        or len(rows) != 90
        or {r[0] for r in rows[::3]} != set(table)
    ):
        raise ValueError("Missing or duplicate pair")
    history, donor, recipient, dnorm, rnorm, repeat = [], [], [], [], [], []
    flags = []
    for j in range(30):
        a, b, c = rows[3 * j : 3 * j + 3]
        if (
            not a[0] == b[0] == c[0]
            or a[1] != c[1]
            or a[1] == "D"
            or b[1] != "D"
            or c[2] != "D age"
        ):
            raise ValueError("Unexpected donor/recipient order")
        years, r0, ra, rs, d0, da, ds = table[a[0]]
        history.append(
            [
                int(da),
                int(ra),
                int(years),
                float(ds == "M"),
                float(rs == "M"),
                int(d0),
                int(r0),
            ]
        )
        repeated_reference = []
        for row, values, expected in [
            (a, recipient, rnorm),
            (b, donor, dnorm),
            (c, repeat, repeated_reference),
        ]:
            cells = row[-1].split()
            values.append(list(map(float, cells[::3])))
            expected.append(list(map(float, cells[1::3])))
        # Supplemental pair 13 (one-based) is plotted 28th in Figure 1.
        flags.append(
            [
                int(ra) != int(a[2]) or int(da) != int(b[2]),
                recipient[-1] != repeat[-1],
                dnorm[-1] != repeated_reference[0],
                j == 12,
            ]
        )
    panel = tuple(np.array(x, float) for x in (history, donor, recipient, dnorm, rnorm))
    return panel, np.array(repeat, float), np.array(flags, bool)


def khan(folder):
    pdf = PdfReader(folder / "hct-pairs.pdf")

    def extract(pages):
        return " ".join(" ".join(pdf.pages[i].extract_text().split()) for i in pages)

    return parse(extract([18]), extract(range(26, 32)))


def liver(path):
    from xml.etree import ElementTree as ET

    body = ET.parse(path).find(".//table-wrap[@id='pone-0093749-t001']//tbody")

    def years(s):
        if "y" not in s:
            s = "0y" + s
        m = re.fullmatch(r"(\d+)y(?:(\d+)m)?", s)
        if not m or int(m[2] or 0) > 11:
            raise ValueError("Unexpected age format")
        return int(m[1]) + int(m[2] or 0) / 12

    cells = [["".join(c.itertext()).strip() for c in row] for row in body]
    if len(cells) != 36 or any(len(c) != 10 for c in cells):
        raise ValueError("Unexpected liver table")
    result = []
    for d, p, r in zip(cells[::3], cells[1::3], cells[2::3], strict=True):
        if (
            (d[2], r[2]) != ("Donor", "Recipient")
            or d[4] not in ("Father", "Mother", "Stepfather")
            or r[4] not in ("Son", "Daughter")
        ):
            raise ValueError("Unexpected pair label")
        result.append(
            [
                float(d[8]),
                float(r[8]),
                years(d[3]),
                years(r[3]),
                years(p[5]),
                d[4] != "Mother",
                r[4] == "Son",
            ]
        )
    return np.array(result)


def swiss_ages(path):
    """Read Figure 2B independently of Figure 6. Preserve only age histograms."""
    ops = PdfReader(path).pages[4].get_contents().operations
    dots = []
    for i, (args, op) in enumerate(ops[:-6]):
        if (
            op == b"cm"
            and ops[i + 2][1] == b"c"
            and abs(float(ops[i + 2][0][-1]) + 2.097) < 0.02
        ):
            if [b for a, b in ops[i : i + 7]] != [
                b"cm",
                b"m",
                b"c",
                b"c",
                b"c",
                b"c",
                b"f",
            ]:
                raise ValueError("Unexpected marker")
            dots.append(
                (
                    float(args[4]) + float(ops[i + 3][0][-2]) * 0.5,
                    float(args[5]) + float(ops[i + 2][0][-1]) * 0.5,
                )
            )
    panels = []
    for j, lo, hi in [(810, 90, 160), (629, 190, 265), (465, 290, 360)]:
        ticks = np.cumsum([float(ops[j + 4 * i][0][5]) for i in range(11)])
        if not np.allclose(np.diff(ticks), -9.9, atol=0.03):
            raise ValueError("Age axis mismatch")
        values = np.array(
            [
                100 * (y - ticks[-1]) / (ticks[0] - ticks[-1])
                for x, y in dots
                if lo < x < hi
            ]
        )
        age = np.rint(values)
        if max(abs(age - values)) > 0.055:
            raise ValueError("Unexpected noninteger ages")
        panels.append(np.sort(age))
    pooled, d, r = panels
    if (
        len(d) != 42
        or len(r) != 42
        or len(dots) != 168
        or not np.array_equal(pooled, np.sort(np.r_[d, r]))
    ):
        raise ValueError("Age panels inconsistent")
    if [[g.min(), int(np.median(g) + 0.5), g.max()] for g in panels] != [
        [29, 59, 95],
        [29, 57, 95],
        [32, 61, 77],
    ]:
        raise ValueError("Mismatch against Table 1")
    return d, r


def chromosome(path):
    """Digitize separated markers, rejecting letters, axes, and broken rule."""
    with Image.open(path) as image:
        if image.size != (440, 368):
            raise ValueError("Changed image dimensions")
        grey = np.asarray(image.convert("L"))

    def dots(left, right, area, count):
        mask = grey[47:329, left:right] < 105
        pixels = set(zip(*np.nonzero(mask)))
        points = []
        while pixels:
            todo = [pixels.pop()]
            region = []
            while todo:
                i, j = todo.pop()
                region.append(i)
                for pt in ((i - 1, j), (i + 1, j), (i, j + 1), (i, j - 1)):
                    if pt in pixels:
                        pixels.remove(pt)
                        todo.append(pt)
            if len(region) >= area:
                points.append((328.5 - 47 - np.mean(region)) * 1500 / 285)
        if len(points) != count:
            raise ValueError("Mark count changed")
        return np.sort(points)

    return dots(381, 414, 40, 11), dots(295, 361, 30, 14)
