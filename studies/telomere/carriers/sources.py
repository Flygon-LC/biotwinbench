"""Select only public, disease-level table cells for the unranked comparison."""

import hashlib
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import openpyxl

ROOT = Path(__file__).resolve().parent
FILES = {
    "codd.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC8492471.1/41588_2021_944_MOESM4_ESM.xlsx",
        "0bcec2537b7eea0a01e40c7b0b55a47e78d1b977b84793f827bed80cbd2b109f",
    ),
    "dressen.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC6487850.1/PMC6487850.1.xml",
        "a9516759c744528ab01c1070a2db137181ebeebae18eda699ae484ff479f651c",
    ),
    "extra.docx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC12703957.1/mmc2.docx",
        "cd1da74b73488138692383ffed155947a2f0e6802168f8097e7d82ebe6d4e85b",
    ),
    "plos.docx": (
        "https://journals.plos.org/plosgenetics/article/file?type=supplementary&id=info:doi/10.1371/journal.pgen.1012352.s001",
        "65915949ca2fc2d2daa0cf1d435f70ea63a78f8c924e3adbceb3384d611d58a1",
    ),
    "aou.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC13083252.1/41588_2026_2567_MOESM5_ESM.xlsx",
        "de93789d572b2d2a89bf00a25d320a64a479cfc9cc5890ce64391cb409c4b891",
    ),
}
DENOM = {"US": (160680, 138), "UK": (457261, 203)}


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Source mismatch in " + path.name)


def inputs(path, download=False):
    if download:
        path.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        p = path / name
        if download and not p.exists():
            with urlopen(url, timeout=90) as f:
                b = f.read()
            if hashlib.sha256(b).hexdigest() != digest:
                raise ValueError("Changed source")
            p.write_bytes(b)
        verify(p, digest)


def read(path, download=False):
    inputs(path, download)
    verify(
        ROOT / "PLAN.md",
        "ba5993c30d26512e11997f315f3a9442b8dc353977dc7ca9c14d6de8c6aaa91e",
    )
    with ZipFile(path / "plos.docx") as archive:
        table = ET.fromstring(archive.read("word/document.xml")).findall(".//{*}tbl")[2]
        cells = [
            ["".join(c.itertext()).strip() for c in r.findall("{*}tc")]
            for r in table.findall("{*}tr")
        ]
    if len(cells) != 37 or cells[0][-2:] != ["DiscovEHR", "UK Biobank"]:
        raise ValueError("Wrong carrier table")
    book = openpyxl.load_workbook(path / "aou.xlsx", read_only=True, data_only=True)
    try:
        aou = list(book.worksheets[4].values)
    finally:
        book.close()
    if "LTL-PGS" not in aou[1][43] or "residual" not in aou[1][47]:
        raise ValueError("Wrong PheWAS columns")
    bycode = {str(r[0]): r for r in aou[3:]}

    def combine(codes, k):
        items = [(float(bycode[c][k]), float(bycode[c][k + 1])) for c in codes]
        if any(se <= 0 for _, se in items):
            raise ValueError("Invalid association uncertainty")
        return sum(b / se**2 for b, se in items) / sum(1 / se**2 for _, se in items)

    panel = []
    for line in (ROOT / "PLAN.md").read_text().split("~~~")[1].splitlines()[1:]:
        number, family, label, *codes = line.split()
        i = int(number)
        row = cells[i + 3]
        values = {
            cohort: tuple(int(row[j + k].split()[0]) for k in (0, 1))
            for cohort, j in [("US", 2), ("UK", 6)]
        }
        panel.append(
            {
                "id": i,
                "family": family,
                "label": label,
                "pgs": combine(codes, 43),
                "residual": combine(codes, 47),
                **values,
            }
        )
    return panel
