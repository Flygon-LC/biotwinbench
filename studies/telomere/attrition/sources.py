"""Public aggregate data, three longitudinal or cross-sectional assays and timing maps."""

import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as etree
from zipfile import ZipFile

import numpy as np

from biotwinbench.simulators.telomere_timing import relative
from studies.telomere.timing.sources import (
    ARMS,
    FIRST,
    PAPERS,
    PMC,
    SECOND,
    control,
    order,
)

HERE = Path(__file__).parent
FILES = {
    "a.pdf": (
        PAPERS["a.pdf"],
        "819e11f4d405e3ec2e83847d9285310e602bd44aa4bf165359f8ac9aa12efa23",
    ),
    "t.pdf": (
        PAPERS["t.pdf"],
        "794dde5e853f6f83f05b405fb8793139eb71f93de86cef437f235e6b218900d5",
    ),
    "trio.zip": (
        PAPERS["trio.zip"],
        "4c0fff39330c04708053a0f3717c18b5f08dbede48e7042443930d9c393ef75d",
    ),
    "series.xlsx": (
        PMC + "PMC11189484.1/41467_2024_48917_MOESM5_ESM.xlsx",
        "0238108e1fe067ddceadd314471cc419d818fe424f513799e72055d46287bd96",
    ),
    "optical.docx": (
        PMC + "PMC5668947.1/supp_gr.222422.117_Supplemental_Table_S1.docx",
        "376ca67ab8bb3806ac9d18d77626aee61f18592a7430183274fba12e34037c10",
    ),
    "bj.jpg": (
        "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/cd71/491830/56c1469970f6/zmk0080427810001.jpg",
        "2b5a86c8e663cacf8cc2a1608cb07c8b65585d2e21bc46ac99e4e424d73bff76",
    ),
}


def fetch(folder, download):
    folder.mkdir(exist_ok=True, parents=True)

    def verify(item):
        key, (url, digest) = item
        p = folder / key
        if p.resolve().parent != folder.resolve():
            raise ValueError("Invalid path")
        if download and not p.exists():
            with urlopen(url, timeout=120) as r:
                data = r.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError("Source changed")
            p.write_bytes(data)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Input mismatch")

    with ThreadPoolExecutor(3) as jobs:
        list(jobs.map(verify, FILES.items()))


def rows(path, name=None):
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return list((book[name] if name else book.active).values)
    finally:
        book.close()


def panel(folder):
    data = rows(folder / "series.xlsx")
    lookup = {}
    for row in data[1:]:
        key = float(row[0].split("_")[1]), row[2][3:] + row[3].lower()
        if key in lookup:
            raise ValueError("Repeated end")
        lookup[key] = [
            row[data[0].index(k)] for k in ["Reads", "Mean", "Median", "SD", "Q25"]
        ]
    seq = np.asarray(
        [
            [lookup[t, arm] for arm in ARMS]
            for t in (66.2, 68.7, 71.4, 85.0, 96.0, 106.1)
        ],
        float,
    )
    if not np.isfinite(seq).all() or np.min(seq[:, :, 0]) < 1:
        raise ValueError("Incomplete summary")
    seq[:, :, 1:] /= 1000
    return seq


def optical(path, variance=False):
    with ZipFile(path) as book:
        xml = etree.fromstring(book.read("word/document.xml"))
    rows = [
        ["".join(c.itertext()).strip() for c in r.findall("{*}tc")]
        for r in xml.findall(".//{*}tr")
    ]
    if rows[1][1:4] != ["IMR90-PD17", "IMR90-PD45", "IMR90-senescence"]:
        raise ValueError("Table S1 headings")
    n = np.zeros((3, len(ARMS)))
    total = n.copy()
    sq = n.copy()
    for row in rows[3:-1]:
        k = row[0].split("(")[0]
        if k not in ARMS:
            continue
        i = ARMS.index(k)
        for t, x in enumerate(row[1:10:3]):
            if x in ("nd", "nr", "INP", "N/A"):
                continue
            match = re.fullmatch(r"([\d.]+)\s*±\s*([\d.]+)\s*\((\d+)\)", x)
            if not match:
                raise ValueError("Unexpected summary")
            n[t, i] += int(match[3])
            total[t, i] += float(match[1]) * int(match[3])
            sq[t, i] += (int(match[3]) - 1) * float(match[2]) ** 2 + int(
                match[3]
            ) * float(match[1]) ** 2
    if variance:
        return (sq - total**2 / np.maximum(n, 1)) / np.maximum(n * (n - 1), 1)
    return np.stack([n, total / np.maximum(1, n)], axis=2)


def digitize(path, threshold=172):
    from PIL import Image

    with Image.open(path) as im:
        p = np.asarray(im.convert("L"))
    if p.shape != (757, 628):
        raise ValueError("Unrecognized graph")
    values = []
    for arm in ARMS:
        j = 2 * (int(arm[:-1]) - 1) + int(arm[-1] == "q")
        x = round(41 + 584 * (j + 0.5) / 48)
        bar = np.median(p[430:723, x - 4 : x + 5], 1)
        top = 431 + np.flatnonzero(bar > threshold)[-1]
        values.append((723 - top) / 6.6)
    return np.array(values)


def load(folder, download=False):
    fetch(folder, download)
    with ZipFile(folder / "trio.zip") as archive:
        r = rows(BytesIO(archive.read("sfig1_source_data.xlsx")), "sfig1hij")
    if r[0][:3] != ("chr_arm", "telomere_length", "role"):
        raise ValueError("Child length columns changed")
    length = np.array(
        [
            np.median([v[1] for v in r[1:] if v[0] == "chr" + k and v[2] == "child"])
            for k in ARMS
        ]
    )

    def rank(x):
        return relative(x, x)

    earlier = (rank(order(FIRST)) + rank(order(SECOND))) / 2
    return (
        panel(folder),
        optical(folder / "optical.docx"),
        length,
        {"earlier": earlier, "tp": rank(control(folder / "t.pdf"))},
        [digitize(folder / "bj.jpg", t) for t in (172, 155, 195)],
    )
