"""Pinned public data, privately cached. Keep individual rows in memory only."""

import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import numpy as np

from biotwinbench.simulators.telomere_readout import Study, combine, family_weight

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "bee.xlsx": (
        "https://ndownloader.figshare.com/files/57487375",
        "be0be89c89dba7f8f98354131558cbce449f1fc2a44e155b0ca4694a755c4100",
    ),
    "cohorts.csv": (
        "https://zenodo.org/api/records/1240965/files/Smoking_meta-analysis_data_published.csv/content",
        "324e3d0f4bdac8187dbe8aba57938de9ef8b090424dde01501ab5625f0f0d56d",
    ),
    "nettle.csv": (
        "https://zenodo.org/records/3929510/files/empirical%20data.csv",
        "1c645d89ee6b4cb4a62b97d3c94656c62bc3f3371723ee8bc1b4a40cf697ba19",
    ),
    "dutch.xml": (
        BASE + "PMC5268389.1/PMC5268389.1.xml",
        "52008e0e2c90d445c2364e755eb30f37b3a9368942f3422ac958d79d18fa560e",
    ),
    "satsa.xlsx": (
        BASE + "PMC7012595.1/elife-51507-supp2.xlsx",
        "eb2ce18467693d27338f215c3b81609e62a0f222e87c6f11b679320aa3db6269",
    ),
    "ratts.pdf": (
        "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2012.00271/pdf",
        "2e0270a20bb52b0f8016e35be1cbd95613e12c5ee6ef56c45d839496c32f3d89",
    ),
}
PLAN = "84ad30249ce3f1d00e4c021a0a14f35c6c33ed4d95efe93d055d6127d7a65417"


def verify(folder, fetch=False):
    if sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    folder = Path(folder).expanduser().resolve()
    if folder.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Cache must be outside the checkout")
    if fetch:
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not folder.is_dir() or folder.stat().st_mode & 0o077:
        raise ValueError("Use a private mode 0700 cache directory")

    def one(name):
        url, digest = FILES[name]
        target = folder / name
        if target.is_symlink():
            raise ValueError("Cache entry is a symlink")
        if not target.exists() and fetch:
            for i in range(3):
                try:
                    with urlopen(url, timeout=75) as src:
                        raw = src.read(6_000_000)
                    break
                except OSError:
                    if i == 2:
                        raise
                    time.sleep(i + 1)
            if sha256(raw).hexdigest() != digest:
                raise ValueError("Download changed " + name)
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                tmp.write(raw)
            Path(tmp.name).replace(target)
        raw = target.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Bad digest " + name)
        return name, raw

    with ThreadPoolExecutor(3) as pool:
        return dict(pool.map(one, FILES))


def cohorts(blob):
    result = []
    for row in csv.DictReader(io.StringIO(blob.decode("utf8"))):
        if row["acronym"] == "ESTHER" and row["correlation"] == "NA":
            continue
        n = int(row["n.S"]) + int(row["n.NS"])

        def moments(v, row=row):
            return combine(
                [
                    (
                        int(row["n." + g]),
                        float(row["mean.TL." + v + "." + g]),
                        float(row["sd.TL." + v + "." + g]),
                    )
                    for g in ("S", "NS")
                ]
            )

        first, sd0 = moments("baseline")
        later, sd1 = moments("followup")
        if row["method"] not in ("TRF", "qPCR") or row["blind"] not in ("yes", "no"):
            raise ValueError("Unknown protocol")
        result.append(
            Study(
                row["acronym"],
                row["country"],
                row["method"] == "TRF",
                float(row["mean.fu"]),
                float(row["mean.age.baseline"]),
                row["blind"] == "yes",
                n,
                int(row["n.S"]),
                first,
                later,
                sd0,
                sd1,
                float(row["correlation"]),
            )
        )
    if len({v.name for v in result}) != 17 or sum(v.n for v in result) != 11980:
        raise ValueError("Population changed")
    return result


def nettle(blob):
    results = {}
    for rec in csv.DictReader(io.StringIO(blob.decode("utf8"))):
        visits = results.setdefault(rec["Person"], {})
        if rec["Time"] in visits:
            raise ValueError("Repeated visit")
        visits[rec["Time"]] = [float(rec[k]) for k in ("qPCR", "TRF.Mean")]
    if len(results) != 20 or any(set(v) != {"1", "2"} for v in results.values()):
        raise ValueError("Unexpected visit count")
    x = np.array([[v["1"], v["2"]] for v in results.values()])
    if not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError("Invalid length")
    return x


def dutch(blob):
    t = list(ET.fromstring(blob).iter("table-wrap"))[2]
    rows = [["".join(c.itertext()) for c in row] for row in t.iter("tr")]

    def stats(i):
        v = np.array([x[1:] for x in rows[i : i + 6]], float)
        # Only the lower triangle contains correlations (above it are covariances).
        return [
            (v[1, 0] + v[4, 3]) / 2,
            (v[3, 1] + v[4, 0]) / 2,
            (v[3, 0] + v[4, 1]) / 2,
        ]

    if rows[0][1] != "MZ twin 1" or rows[9][1] != "DZ twin 1":
        raise ValueError("Table headings changed")
    groups = {"MZ": stats(3), "DZ": stats(11)}
    groups["both"] = np.mean(list(groups.values()), axis=0).tolist()
    return {
        k: {"r": r, "s": s, "a": a, "own": family_weight(r, s, a)}
        for k, (r, s, a) in groups.items()
    }
