"""Test transfer to group-level short-telomere frequencies."""

import json
import re
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import NormalDist
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import numpy as np

from .pattern import patterns
from .sources import clinical

URL = "https://haematologica.org/article/download/7248/44390"
HASH = "6ddac222345e2d34774af1c7ee9ba475c044af5e200717e8587a92d3e905bb17"
GROUPS = ("DC", "DBA", "FA", "SDS")
norm = NormalDist()


def probit(k, n):
    return np.vectorize(norm.inv_cdf)((k + 0.5) / (n + 1))


def predict(others, offset):
    return np.vectorize(norm.cdf)((others - offset) @ ((1 - np.eye(5)) / 4) + offset)


def panels(folder, download=False):
    from pypdf import PdfReader

    if (
        sha256(Path(__file__).with_name("TAIL.md").read_bytes()).hexdigest()
        != "41bfa21ab86d1b3510924d862b9ad862f64dbcd9a3ec39107879133928890183"
    ):
        raise ValueError("tail plan changed")
    path = folder / "h.pdf"
    if download and not path.exists():
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != HASH:
            raise ValueError("unexpected supplement")
        with path.open("xb") as f:
            f.write(raw)
    if sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("supplement changed")
    reader = PdfReader(path)
    tables = []
    for i in [2, 4]:
        lines = "\n".join(reader.pages[j].extract_text() for j in [i, i + 1])
        cells = re.findall(
            r"(Granulocytes|Lymphocytes|CD45\+ naïve T cells|CD45- memory T cells|CD20\+ B cells|CD57\+ NK/NKT cells)\s+(\d+)/(\d+)",
            lines,
        )
        if (
            len(cells) != 24
            or [x[0] for x in cells]
            != [
                "Granulocytes",
                "Lymphocytes",
                "CD45+ naïve T cells",
                "CD45- memory T cells",
                "CD20+ B cells",
                "CD57+ NK/NKT cells",
            ]
            * 4
        ):
            raise ValueError("cell order")
        counts = np.array([row[1:] for row in cells], int).reshape(4, 6, 2)
        if list(counts[:, 1, 1]) != [100, 34, 30, 14]:
            raise ValueError("group order")
        tables.append(counts[:, [2, 3, 4, 5, 0]])
    p = patterns(folder, download)
    table = ET.parse(folder / "3355073.xml").findall(".//table-wrap")[0]
    width = np.array(
        [float("".join(c.itertext())) for c in table.findall(".//tr")[8][-5:]]
    )[[2, 3, 1, 4, 0]]
    raw = (folder / "11265777.xml").read_bytes()
    clinical(raw)
    statuses = []
    for row in ET.fromstring(raw).findall(".//table-wrap")[1].findall(".//tbody/tr"):
        cells = row.findall("td")
        if len(cells) == 1:
            continue
        labels = [cells[j].text for j in [5, 7, 9, 11, 3]]
        if "Not available" in labels:
            continue
        if not set(labels) <= {"NTel", "STel", "VSTel"}:
            raise ValueError("unknown status")
        statuses.append([s == "VSTel" for s in labels])
    if len(statuses) != 20:
        raise ValueError("wrong flag denominator")
    return (
        tables,
        p,
        width / (2 * norm.inv_cdf(0.99)),
        probit(np.sum(statuses, axis=0), 20),
    )


def analyze(table, p, sd, liver):
    k, n = table[..., 0], table[..., 1]
    y = k / n
    z = probit(k, n)
    c = p["carrier"]
    shapes = {
        "carrier": c / sd,
        "shared": c.mean() / sd,
        "common_sd": c / sd.mean(),
        "age18": (p["scaled_age18"] + c.mean()) / sd,
        "clinical": liver,
        "refit": (z.sum(0) - z) / 3,
        "flat": np.zeros(5),
    }
    guesses = {key: predict(z, v) for key, v in shapes.items()}
    guesses["average"] = y @ ((1 - np.eye(5)) / 4)
    losses = {key: np.square(100 * (v - y)).mean(1) for key, v in guesses.items()}
    perm = [
        np.square(100 * (predict(z, np.array(t) / sd) - y)).mean()
        for t in permutations(c)
    ]
    rank = int(np.sum(np.array(perm) <= perm[0] + 1e-9))
    return {
        "rmse": {key: float(np.sqrt(v.mean())) for key, v in losses.items()},
        "by_group": {key: np.sqrt(v).tolist() for key, v in losses.items()},
        "rank": rank,
        "passed": bool(
            rank == 1
            and all(
                losses["carrier"].mean() < v.mean()
                for key, v in losses.items()
                if key != "carrier"
            )
        ),
    }


def run(folder, download=False):
    tables, p, sd, liver = panels(folder, download)
    return {
        key: analyze(t, p, sd, liver)
        for key, t in zip(("percentile", "z_score"), tables, strict=True)
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
