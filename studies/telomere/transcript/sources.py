"""Extract aggregate measurements from pinned public tables and figure geometry."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import openpyxl
import pymupdf

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "paper.pdf": (
        "PMC12242772.1/PMC12242772.1.pdf",
        "2443f98a6df1e0ecfbf5e91875ead47ee45b710d16da5908b247252f1d4c4405",
    ),
    "sup.zip": (
        "PMC12242772.1/gkaf597_supplemental_files.zip",
        "b090ce11969d518741a4808aa059a35b48349b2a9a53d164f6295ea586af169e",
    ),
    "trio-source.zip": (
        "PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip",
        "4c0fff39330c04708053a0f3717c18b5f08dbede48e7042443930d9c393ef75d",
    ),
    "adult.xlsx": (
        "PMC13195165.1/41467_2026_71172_MOESM3_ESM.xlsx",
        "89be760a09eb0d02743941596654d932cbc4d0bb57e1aad3a190e0baf4adb0d4",
    ),
    "size.xml": (
        "PMC2695537.1/PMC2695537.1.xml",
        "2e75f3009a91e2a1bbdc65a6bc260cd72d61b24122a2dbbfb95f55127e0b0fee",
    ),
}


def check(ok):
    if not ok:
        raise ValueError("Source or geometry mismatch")


def verify(folder, download):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    for file, (path, digest) in FILES.items():
        dest = folder / file
        check(dest.resolve().parent == folder)
        if download and not dest.exists():
            with urlopen(BASE + path, timeout=150) as response:
                b = response.read(30000000)
            check(hashlib.sha256(b).hexdigest() == digest)
            with dest.open("xb") as f:
                f.write(b)
        check(hashlib.sha256(dest.read_bytes()).hexdigest() == digest)
    return folder


def points(path):
    out = []
    with pymupdf.open(path / "paper.pdf") as doc:
        for obj in doc[12].get_drawings():
            b = obj["rect"]
            x, y = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
            if (
                156 < x < 289
                and 500 < y < 602
                and abs(b.width - 2.64) < 0.02
                and abs(b.height - 2.64) < 0.02
            ):
                out.append(
                    (
                        (x - 158.94) / 11.39,
                        0.5 + (597.66 - y) / 26.52,
                        int(obj["fill"][0] > 0.5),
                    )
                )
    x, y, g = np.array(out).T
    check(
        len(x) == 69 and sum(g) == 42 and abs(np.corrcoef(x, y)[0, 1] + 0.4003) < 0.002
    )
    return x, y, g


def sheet(file, tab=None):
    w = openpyxl.load_workbook(file, read_only=True, data_only=True)
    try:
        return list((w[tab] if tab else w.active).values)
    finally:
        w.close()


def tables(path):
    with ZipFile(path / "sup.zip") as z:

        def read(n):
            (name,) = [
                x for x in z.namelist() if x.startswith(f"Supplementary Table {n}_")
            ]
            return [r for r in sheet(BytesIO(z.read(name)))[2:] if r[0]]

        typ = {r[0]: r[6] for r in read(1)}
        prom = {r[0]: [int(x == "O") for x in r[1:4]] for r in read(3)}
        meta = read(7)
        with pymupdf.open(
            stream=z.read("Supp_info_NAR_Hsieh_June_2025.pdf"), filetype="pdf"
        ) as doc:
            data = {}
            for name, index, h, n, cut in [
                ("Blood", 7, 6.4, 222, 60),
                ("Fibroblast", 8, 6.11, 132, 70),
            ]:
                page = doc[index]
                keys = [
                    w.replace("−", "-")
                    for w in page.get_text().splitlines()
                    if w.startswith("chr")
                ][:61]
                check(
                    len(set(keys)) == 61
                    and all(typ[x] == "Type I" for x in keys[:38])
                    and all(typ[x] == "Type II" for x in keys[38:42])
                    and all("_ITS" in x for x in keys[42:])
                )
                rows = sorted(
                    (int(r[2]), r[5])
                    for r in meta
                    if r[4] == "Healthy" and r[5].startswith(name)
                )
                check(len(rows) == n)
                age = np.array([x for x, _ in rows])
                source = np.array([x for _, x in rows])
                ds = page.get_drawings()

                def grid(height, size, ds=ds, n=n):
                    tiles = [
                        (round(d["rect"].y0, 1), round(d["rect"].x0, 1), d["fill"])
                        for d in ds
                        if abs(d["rect"].height - height) < 0.012
                        and 1 < d["rect"].width < 4
                    ]
                    check(
                        len(tiles) == n * size
                        and len({(a, b) for a, b, _ in tiles}) == n * size
                        and len({a for a, _, _ in tiles}) == size
                    )
                    return np.array([c for _, _, c in sorted(tiles)]).reshape(
                        size, n, 3
                    )

                bar = grid(0.75 * h, 2)
                _, order = np.unique(-bar[0, :, 0], return_inverse=True)
                check(np.array_equal(order, np.unique(age, return_inverse=True)[1]))
                check(
                    np.array_equal(bar[1, :, 0] > 0.99, age < 30)
                    and np.array_equal(bar[1, :, 1] < 0.15, age >= cut)
                )
                color = grid(h, 61)
                palette = np.unique(color.reshape(-1, 3), axis=0)
                brightness = np.array([0.21, 0.72, 0.07])
                colors = palette @ brightness
                levels = np.searchsorted(np.sort(colors), color @ brightness - 1e-8)
                check(
                    levels.max() < len(colors) and len(np.unique(levels)) == len(colors)
                )
                data[name] = {
                    "keys": keys,
                    "age": age,
                    "source": source,
                    "levels": levels,
                    "cut": cut,
                }
    return data, prom


def dna(path, keys, prom):
    a = sheet(path / "adult.xlsx", "Supplementary Data 7")
    check(a[4][6] == "Batch modeled as a fixed effect" and a[5][6] == "Beta adjusted")
    adult = {r[0]: r[6] for r in a if str(r[0]).startswith("chr")}
    with ZipFile(path / "trio-source.zip") as z:
        values = sheet(BytesIO(z.read("sfig1_source_data.xlsx")), "sfig1hij")
    wise = ElementTree.parse(path / "size.xml").findall(".//table-wrap")[1]
    size = {"chr" + r[0].text: float(r[1].text) for r in wise.findall(".//tr")[1:]}
    use = [k for k in keys[:38] if k in adult]
    check(len(use) == 35)
    chrom = np.array([int(k[3:-1]) for k in use])
    static = np.array(
        [
            [
                float(k[-1] == "q"),
                size[k],
                size[k[:-1] + "p"] + size[k[:-1] + "q"],
                *prom[k],
            ]
            for k in use
        ]
    )
    external = np.array(
        [
            [
                np.median(
                    [x for name, x, role in values[1:] if name == k and role == "child"]
                ),
                -adult[k],
            ]
            for k in use
        ]
    )
    check(np.isfinite(external).all())
    return chrom, static, external, np.array([keys.index(k) for k in use])
