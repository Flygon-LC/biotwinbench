"""Load the open spreadsheet and pin the figure used for the external coefficient."""

from contextlib import closing
from hashlib import sha256
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
TABLE = "pone.0189467.s002.xlsx"
PLOT = "41467_2023_37193_Fig6_HTML.jpg"
FILES = {
    "PMC4136521.xml": (
        "PMC4136521",
        "3ec2464803e0ce0d749e8595f4374cecec7614f4d09be729ff189b4eb077e58b",
    ),
    TABLE: (
        "PMC5744955",
        "fe051b960d7bb76094516fa6dc468f6ce66338ce4b08d2bf47f1a503f1aa060a",
    ),
    PLOT: (
        "PMC10023792",
        "a7fc69049414555db06b63c4cb86e4f12fbd050b1081bfd5b954f6ec0a8fbe53",
    ),
}


def med(time, y):
    survival = 1
    for t in np.unique(time):
        survival *= 1 - y[time == t].sum() / sum(time >= t)
        if survival <= 0.5 + 1e-12:
            return int(t)
    return None


def load(folder, download=False):
    folder.mkdir(exist_ok=True, parents=True)
    for file, (paper, digest) in FILES.items():
        path = folder / file
        if download and not path.exists():
            remote = paper + ".1.xml" if file.endswith(".xml") else file
            buf = urlopen(ROOT + paper + ".1/" + remote, timeout=75).read()
            if sha256(buf).hexdigest() != digest:
                raise ValueError("Download changed")
            path.write_bytes(buf)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Check source " + file)
    with closing(load_workbook(folder / TABLE, read_only=True, data_only=True)) as wb:
        raw = list(wb["Raw data"].values)
    if raw[1][:9] != (
        "cohort",
        "lung",
        "blood",
        "AT2",
        "non-AT2",
        "AT2",
        "non-AT2",
        "1=diseased",
        "Survival in months",
    ):
        raise ValueError("Column definitions changed")

    def subset(cols):
        out = np.array(
            [
                [r[j] for j in (8, 7, *cols)]
                for r in raw[2:]
                if r[0] == "spor" and all(r[j] is not None for j in (8, 7, *cols))
            ],
            float,
        )
        return out

    data = {
        "lung": subset([1]),
        "paired": subset([1, 2]),
        "cells": subset([3, 4, 5, 6]),
    }
    if [len(x) for x in data.values()] != [34, 26, 15]:
        raise ValueError("Sample counts changed")
    for name, expected, deaths in [("lung", [22, 63], 26), ("cells", [26, 60], 9)]:
        a = data[name]
        low = a[:, 2] < np.median(a[:, 2])
        if (
            sum(a[:, 1]) != deaths
            or [med(a[m, 0], a[m, 1]) for m in (low, ~low)] != expected
        ):
            raise ValueError(
                "Could not reconcile status coding with published survival"
            )
    return data
