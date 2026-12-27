"""Read three public tables locally, retaining only two early telomere results."""

import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from biotwinbench.simulators.telomere_reserve import Panel, Prefix

FILES = {
    "sturm.csv": (
        "https://ndownloader.figshare.com/files/33207965",
        "d17808caa67130a4758dd681ad033f4ffbcdb8b73b384aaa5c3f0b5451883949",
    ),
    "lee_s1.docx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4669191.1/pone.0144177.s001.docx",
        "3c3c46505e933b8c87e8cb74e22e7c52482acf504cc739cb030b5ffe587da4d1",
    ),
    "lee_s2.docx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4669191.1/pone.0144177.s002.docx",
        "3c74c9b873c98fd6d4985d85bd7a88cb56ed39a30e13bc6a04ac1a67bda51341",
    ),
}


def verify(folder, download=False):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Cache must be outside the checkout")
    if download:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("Use a private, mode 0700 cache directory")
    for name, (url, expected) in FILES.items():
        path = root / name
        if path.is_symlink():
            raise ValueError("Cache entry is a symlink")
        if not path.exists() and download:
            with urlopen(url, timeout=90) as response:
                content = response.read(4000000)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Download changed for {name}")
            with NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cache checksum mismatch for {name}")
    return root


def sturm(path, conditions=("Control_21", "Control_3")):
    series = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(
                row[k]
                for k in ("Cell_Line", "Study_Part", "Treatment", "Replicate_Line")
            )
            if key[0] not in ("HEK293", "") and key[2] in conditions:
                series[key].append(row)
    records = []
    for key, observations in sorted(series.items()):
        visits = sorted(observations, key=lambda r: float(r["Days_Grown"]))
        early = []
        for i, row in enumerate(visits):
            raw = row["Telomere_Length"]
            if raw not in ("", "NA", "nan") and float(raw) > 0:
                early.append(
                    (
                        float(row["Days_Grown"]),
                        float(row["Population_Doublings_DI"]),
                        float(raw),
                    )
                )
            if len(early) == 2:
                break
        if len(early) < 2 or i == len(visits) - 1:
            continue
        prefix = Prefix(
            float(row["Donor_Age"]),
            float(row["Sex"].lower() == "female"),
            float(row["Passage"]),
            *early,
        )
        later = visits[i + 1 :]
        records.append(
            (
                key[0],
                prefix,
                [float(r["Days_Grown"]) for r in later],
                [float(r["Population_Doublings_DI"]) for r in later],
            )
        )
    return Panel.build(records)


def table(path):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with ZipFile(path) as workbook:
        doc = ElementTree.fromstring(workbook.read("word/document.xml"))
    return [
        [" ".join("".join(cell.itertext()).split()) for cell in row.iter(ns + "tc")]
        for row in doc.iter(ns + "tr")
    ]


def lee(root):
    growth, lengths = (table(root / f"lee_s{i}.docx") for i in [1, 2])
    if len(growth) != 29 or len(lengths) != 29:
        raise ValueError("Unexpected number of rows")
    records = []
    for i in range(1, 29, 2):
        days, counts = growth[i : i + 2]
        tl = lengths[i]
        if days[0] != tl[0]:
            raise ValueError("Unmatched donor labels")
        age, sex = days[0].split("/")
        visits = {}
        for k, name in enumerate(growth[0]):
            if not name.startswith("P"):
                continue
            if bool(days[k]) != bool(counts[k]):
                raise ValueError("Incomplete growth observation")
            if days[k]:
                visits[int(name[1:])] = (float(days[k]), float(counts[k]))
        prefix = Prefix(
            float(age),
            float(sex.strip().upper() == "F"),
            3,
            *[
                (*visits[p], float(tl[lengths[0].index(f"P{p}")].split("(")[0]))
                for p in (1, 3)
            ],
        )
        later = [visits[p] for p in sorted(visits) if p > 3]
        records.append((i, prefix, *zip(*later, strict=True)))
    return Panel.build(records)


def panels(folder, download=False):
    root = verify(folder, download)
    groups = {"sturm": sturm(root / "sturm.csv"), "lee": lee(root)}
    for data, expected in zip(
        groups.values(), [(9, 16, 276), (14, 14, 97)], strict=True
    ):
        if (
            len(np.unique(data.donor)),
            len(np.unique(data.series)),
            len(data.y),
        ) != expected:
            raise ValueError("Unexpected observation coverage")
    return groups
