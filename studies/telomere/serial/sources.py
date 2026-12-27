"""Published aggregate tables for four sorted cell types, plus an assay check."""

from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from studies.telomere.longitudinal.adults import FILES as PAIRED
from studies.telomere.tissues.sources import verify

HERE = Path(__file__).parent
FILES = {
    "PMC4764743.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4764743.1/PMC4764743.1.xml",
        "d555099bde4802caa42e3b973ca792193a60a4cbf3dd73d38c25d8de883ff692",
    ),
    "cells.docx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4764743.1/5371050.f1.docx",
        "9576dfd204606c453a1a2603e07a51ae0e901c6af19018715b13bb9090063009",
    ),
    "twin.csv": PAIRED["twin.csv"],
}


def triangle(rows):
    r = np.eye(4)
    for i in range(4):
        for j in range(i + 1, 4):
            r[i, j] = r[j, i] = float(rows[i + 1][j + 1].split("*")[0].split("∗")[0])
    return r


def load(folder, download=False):
    folder = verify(folder, download, FILES)
    main = ElementTree.parse(folder / "PMC4764743.xml")
    matrices = []
    for t in main.findall(".//table-wrap")[1:3]:
        rows = [
            ["".join(c.itertext()).strip() for c in row] for row in t.findall(".//tr")
        ]
        if rows[0][1:5] != ["B", "CD8+CD28−", "CD8+CD28+", "CD4+"]:
            raise ValueError("Unexpected order")
        matrices.append(triangle(rows))
    with ZipFile(folder / "cells.docx") as z:
        doc = ElementTree.fromstring(z.read("word/document.xml"))
    for e in doc.iter():
        e.tag = e.tag.split("}")[-1]
    t4, t5, t6 = [
        [
            ["".join(t.text or "" for t in c.iter("t")) for c in row.iter("tc")]
            for row in tbl.iter("tr")
        ]
        for tbl in list(doc.iter("tbl"))[3:6]
    ]
    if t4[0][1] != "Unadjusted" or t5[0][1] != "r":
        raise ValueError("Unexpected supplementary headings")
    a = np.array([float(r[1]) for r in t4[2:6]])
    b = np.array([float(r[1]) for r in t5[1:5]])
    return (*matrices, triangle(t6), a, b)
