"""Read a public supplement, keeping follow-up fields separate from predictors."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from studies.telomere.tissues.sources import verify

US = "PMC7135931.xml"
DE = "12035_2021_2315_MOESM1_ESM.xlsx"
ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    US: (
        ROOT + "PMC7135931.1/PMC7135931.1.xml",
        "50789dc37da127d203bbdc1e09b0c8cd78a59d32b05d74842abac4e23fd1d109",
    ),
    DE: (
        ROOT + "PMC8128833.1/" + DE,
        "ad75997f9d6e7ab63e8c212bd799f2b9b728225a9c64bc87a205744180d6f91d",
    ),
}


@dataclass
class Cohort:
    clinical: np.ndarray
    ratios: np.ndarray
    disability: np.ndarray
    progression: np.ndarray
    relapse: np.ndarray


def event(rows, i):
    return np.array(
        [[r[i], {"Censored": 0, "Event": 1}[r[i + 1]]] for r in rows], float
    )


def load(folder, download=False):
    import openpyxl

    p = verify(folder, download, FILES)
    doc = ET.parse(p / US)
    line = " ".join(" ".join(doc.getroot().itertext()).split())
    if (
        "1.4 times the odds of converting to SP MS" not in line
        or "0.25 0.11 to 0.39" not in line
    ):
        raise ValueError("Changed external study")
    book = openpyxl.load_workbook(p / DE, read_only=True, data_only=True)
    try:
        head, *rows = book["Cross-sectional"].values
    finally:
        book.close()
    if (
        head[7] != "Group"
        or head[13] != "EDSS at baseline"
        or head[19] != "Time to SPMS conversion (months)"
        or head[30] != "EDSS at year 10"
    ):
        raise ValueError("Changed schema")
    rows = [r for r in rows if r[7] == "RRMS"]
    if len(rows) != 40 or len({r[0] for r in rows}) != 40:
        raise ValueError("Person count")

    def number(v):
        return np.nan if v == "NA" else float(v)

    clinical = np.array(
        [
            [
                r[8],
                {"Female": 1, "Male": 0}[r[9]],
                r[11],
                r[12],
                number(r[13]),
                r[13] == "NA",
                r[16] != "None",
            ]
            for r in rows
        ],
        float,
    )
    ratios = np.array([r[1:4] for r in rows], float)
    scores = np.array([[number(v) for v in r[21:31]] for r in rows])
    return Cohort(clinical, ratios, scores, event(rows, 19), event(rows, 17))
