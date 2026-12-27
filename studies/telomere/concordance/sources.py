"""Read pinned public tables and verify the count transcriptions."""

from hashlib import sha256
from urllib.request import urlopen

import numpy as np
import xlrd

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC3355073.1/pgen.1002696.s005.xls"
DIGEST = "271fa74a4b4e17ce9f97ed7c028544e5505bd47102980891e5392555de2128fc"


def workbook(folder, download=False):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "aub.xls"
    if download and not path.exists():
        with urlopen(URL, timeout=90) as r:
            content = r.read()
        if sha256(content).hexdigest() != DIGEST:
            raise ValueError("wrong workbook")
        path.write_bytes(content)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("workbook changed")
    book = xlrd.open_workbook(file_contents=raw)
    result = {}
    for i, (name, count) in enumerate([("fresh", 391), ("frozen", 445)], 1):
        sheet = book.sheet_by_name(f"Data Set {i}")
        if sheet.nrows != count + 1 or sheet.row_values(0) != [
            "age",
            "gender",
            "Lympho",
            "Granulo",
            "CD45RA pos /CD20 neg",
            "CD45RA neg /CD20 neg",
            "CD45RA pos /CD20 pos",
            "CD45RA pos /CD57 pos",
        ]:
            raise ValueError("wrong sheet")
        rows = [sheet.row_values(k) for k in range(1, count + 1)]
        sex = np.array([{"M": 0, "F": 1}[r[1].strip().upper()] for r in rows])
        x = np.array(
            [
                [np.nan if r[k] == "" else float(r[k]) for k in (0, 2, 4, 5, 6, 3, 7)]
                for r in rows
            ]
        )
        if np.nanmin(x[:, 1:]) <= 0:
            raise ValueError("nonpositive length")
        result[name] = (x, sex)
    return result


PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12952280.2/"
PAPERS = {
    "nci.pdf": (
        "https://haematologica.org/article/download/6236/32663",
        "292607983be2de74bf2e747989e1415c2e28aa528c9638936346d6f09b1c9ef0",
    ),
    "PMC12952280.2.xml": (
        PMC + "PMC12952280.2.xml",
        "bf171cbe41bc280f76c9fb46234d1ab0ff1d7194920688627332f7ed007acb9f",
    ),
    "PMC12952280.2.pdf": (
        PMC + "PMC12952280.2.pdf",
        "d88386e4aba8b7e5f4dc8e4a0f1126ba9b7ae9bab51c0d85ba48fd1040c57b29",
    ),
    "BJH-208-1093-s001.pdf": (
        PMC + "BJH-208-1093-s001.pdf",
        "585483e919f2892a92d679346f9d29ba9586dc3fe62bf900f96416b5e76b7129",
    ),
}


def load(folder, download=False):
    import xml.etree.ElementTree as et

    import pymupdf

    data = workbook(folder, download)
    for name, (url, digest) in PAPERS.items():
        p = folder / name
        if download and not p.exists():
            with urlopen(url, timeout=60) as resp:
                raw = resp.read()
            if sha256(raw).hexdigest() != digest:
                raise ValueError(name)
            p.write_bytes(raw)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    with pymupdf.open(folder / "nci.pdf") as doc:
        txt = " ".join(doc[4].get_text().split())
        if not all(
            k in txt
            for k in ["Lymphocytes 63/65 11/127", "≥3/4 lymphocyte subsets 54/55 7/127"]
        ):
            raise ValueError("Alter Table 2")
    rates = np.array([[11 / 127, 63 / 65], [7 / 127, 54 / 55]])
    with pymupdf.open(folder / "BJH-208-1093-s001.pdf") as doc:
        text = " ".join(doc[10].get_text().split())
        groups = []
        for mark in ["n=107", "n=37", "n=103", "N=439"]:
            row = text.split(mark + ") ")[1]
            groups.append(
                [
                    [int(z) for z in s.split()[:2]]
                    for s in (
                        row.split("≥1st percentile ")[1],
                        row.split("<1st percentile ")[1],
                    )
                ]
            )
    groups = np.array(groups)
    groups[-1] -= groups[:-1].sum(axis=0)
    xml = et.parse(folder / "PMC12952280.2.xml")
    tables = [
        [["".join(z.itertext()).strip() for z in tr] for tr in t.findall(".//tr")]
        for t in xml.findall(".//table-wrap")
    ]
    # Cases in Tables 2–4 have concordant flags. Do not retain individual rows.
    flags = np.zeros((2, 2), int)
    for rows in tables[1:4]:
        if rows[1] != ["Lymph", "Gran", "NT", "MT", "B", "NK"]:
            raise ValueError("column order")
        for row in rows[2:]:
            flags[int(row[-7] == "VL"), int(row[-5:-1].count("VL") >= 3)] += 1
    if flags.tolist() != [[5, 0], [0, 18]]:
        raise ValueError(flags)
    cases = np.zeros_like(groups)
    for i, start in enumerate([4, 7, 10, 16]):
        for j in (0, 1):
            cases[i, j, j] = int(tables[4][start + j][2])
    tab = np.stack([groups - cases, cases], axis=-1)
    for axis, offset in [(2, 4), (1, 23)]:
        counts = np.array(
            [
                [[int(x) for x in tables[4][offset + i + j][1:3]] for j in (0, 1)]
                for i in (0, 3, 6, 12)
            ]
        )
        if not np.array_equal(counts, tab.sum(axis=axis)):
            raise ValueError("Table 5 vs S5")
    if (tab < 0).any() or not np.array_equal(cases.sum(axis=0), flags):
        raise ValueError("case table")
    with pymupdf.open(folder / "PMC12952280.2.pdf") as doc:
        pix = pymupdf.Pixmap(doc, doc[7].get_images()[0][0])
        img = np.frombuffer(pix.samples, np.uint8).reshape(615, 2083, 3)
        # Figure 2. Top border of bright red bar. Recover totals using known y ticks.
        n = groups[:3].sum(axis=(1, 2))
        borders = []
        for x in range(278, 1860, 93):
            dark = np.where(img[:510, x, :].max(1) < 35)[0]
            runs = np.split(dark, np.where(np.diff(dark) > 1)[0] + 1)
            borders.append([b.mean() for b in runs if len(b) > 1][-2])
        pixels = np.reshape(borders, (6, 3)).T[:, [0, 2, 3, 4, 5]]
        measures = (490.5 - pixels) * n[:, None] / 474
        marginal = np.rint(measures).astype(int)
        if np.max(abs(marginal - measures)) > 0.15 or not np.array_equal(
            marginal[:, 0], groups[:3, 1].sum(1)
        ):
            raise ValueError("Figure 2 calibration")
    return data, rates, tab, marginal
