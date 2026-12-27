"""Aggregate-only age estimates and external summaries for matching chromosome arms."""

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from studies.telomere.endmap.transfer import INPUTS, JAIN, WISE
from studies.telomere.inheritance.sources import sheet
from studies.telomere.tissues.sources import verify

HERE = Path(__file__).parent
BOOK = "41467_2026_71172_MOESM3_ESM.xlsx"
FILES = {k: INPUTS[k] for k in [JAIN, WISE, "trio-source.zip"]}
FILES[BOOK] = (
    f"https://pmc-oa-opendata.s3.amazonaws.com/PMC13195165.1/{BOOK}",
    "89be760a09eb0d02743941596654d932cbc4d0bb57e1aad3a190e0baf4adb0d4",
)
ARMS = tuple(
    f"chr{n}{s}"
    for n in range(1, 23)
    for s in "pq"
    if s == "q" or n not in [13, 14, 15, 21, 22]
)


def table(path, i):
    rows = sheet(path, f"Supplementary Data {i}")
    start = 3 if i == 7 else 2
    data = [r for r in rows if str(r[0]).startswith("chr")]
    if tuple(r[0] for r in data) != ARMS or not any(
        r[start] == "Beta unadjusted" for r in rows
    ):
        raise ValueError("Unexpected chromosome roster or heading")
    return np.asarray([r[1 : start + 12] for r in data], float)


def sources(folder, download=False):
    path = verify(folder, download, FILES)
    age = table(path / BOOK, 7)
    with ZipFile(path / "trio-source.zip") as z:
        lengths = sheet(BytesIO(z.read("sfig1_source_data.xlsx")), "sfig1hij")
        corr = sheet(BytesIO(z.read("sfig2_source_data.xlsx")), "sfig2j")
        rank = sheet(BytesIO(z.read("fig1_source_data.xlsx")), "fig1d")
    if (
        lengths[0] != ("chr_arm", "telomere_length", "role")
        or corr[0] != ("chr_arm", "r", "group")
        or rank[0][2] != "Karimian_2024_rank"
    ):
        raise ValueError("Source columns changed")

    def summary(child):
        values = [
            [x for arm, x, k in lengths[1:] if arm == label and (k == "child") == child]
            for label in ARMS
        ]
        return np.array([np.median(v) for v in values]), np.array(
            list(map(len, values))
        )

    young, n = summary(True)
    parents, m = summary(False)
    external = {a: v for a, v, _ in corr[1:]}
    independent = {a: v for a, _, v in rank[1:]}
    wise = ElementTree.parse(path / WISE).findall(".//table-wrap")[1]
    size = {"chr" + r[0].text: float(r[1].text) for r in wise.findall(".//tr")[1:]}
    anatomy = np.array(
        [
            [int(a[-1] == "q"), size[a], size[a[:-1] + "p"] + size[a[:-1] + "q"]]
            for a in ARMS
        ]
    )
    return {
        "child": young,
        "parent": parents,
        "child_count": n,
        "parent_count": m,
        "age": age,
        "anatomy": anatomy,
        "source_r": np.array([external[k] for k in ARMS]),
        "independent": np.array([independent[k] for k in ARMS], float),
        "chrom": np.array([int(a[3:-1]) for a in ARMS]),
    }
