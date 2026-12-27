"""Pinned OSF data, baseline-only features. Never write rows or identifiers."""

import csv
import hashlib
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URL = "https://osf.io/download/xhsgw/"
SHA = "860515233cbad326a387760c58c514e4b3cf9761cd01ccdd3aa01f06db4d6e76"
FIRST = ("TS_t2", "laz_t2", "waz_t2", "hcz_t2")
LAST = ("TS_t3", "laz_t3", "waz_t3", "hcz_t3")
KEYS = (
    (
        "dataid",
        "clusterid",
        "block",
        "sex",
        "tr",
        "momage",
        "momheight",
        "ageday_ht2",
        "month_ht2",
        "ageday_at2",
        "ageday_at3",
        "ageday_ht3",
    )
    + FIRST
    + LAST
)


@dataclass
class Visits:
    blocks: np.ndarray
    clusters: np.ndarray
    baseline: np.ndarray
    change: np.ndarray
    gap: int
    repeated: int


def parse(stream):
    rows = []
    for r in csv.DictReader(stream):
        if any(r[k] in ("", "NA") for k in KEYS):
            continue
        if min(float(r[k]) for k in (FIRST[0], LAST[0])) <= 0:
            continue
        rows.append({k: r[k] for k in KEYS})
    counts = Counter(r["dataid"] for r in rows)
    clean = [r for r in rows if counts[r["dataid"]] == 1]
    delayed = []
    x = []
    y = []
    cluster_block = {}
    for r in clean:
        g = r["clusterid"]
        if cluster_block.setdefault(g, r["block"]) != r["block"]:
            raise ValueError("cluster crosses blocks")
        cutoff = max(float(r["ageday_at2"]), float(r["ageday_ht2"]))
        end = min(float(r["ageday_at3"]), float(r["ageday_ht3"]))
        if end <= cutoff:
            raise ValueError("overlapping visits")
        delayed.append(end - cutoff)
        sex = {"male": 1, "female": 0}[r["sex"]]
        arm = {"Nutrition + WSH": 1, "Control": 0}[r["tr"]]
        month = float(r["month_ht2"]) * np.pi / 6
        a, b = (np.array([float(r[k]) for k in keys]) for keys in (FIRST, LAST))
        a[0], b[0] = np.log(a[0]), np.log(b[0])
        x.append(
            [
                float(r["ageday_ht2"]),
                np.sin(month),
                np.cos(month),
                sex,
                arm,
                float(r["momage"]),
                float(r["momheight"]),
                *a,
            ]
        )
        y.append(b - a)
    return Visits(
        np.array([r["block"] for r in clean]),
        np.array([r["clusterid"] for r in clean]),
        np.array(x),
        np.array(y),
        int(min(delayed)),
        len(rows) - len(clean),
    )


def load(folder, download=False):
    path = Path(folder).expanduser() / "xhsgw"
    if download and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("source changed")
        with path.open("xb") as out:
            out.write(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("OSF file mismatch")
    with path.open(encoding="utf-8", newline="") as stream:
        return parse(stream)
