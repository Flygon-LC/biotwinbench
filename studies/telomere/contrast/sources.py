"""Load only published summary features for each specimen. Emit no identifiers."""

import csv
import re
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

XENA = "https://pcawg.xenahubs.net/download/"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7002710.1/"
FILES = {
    "assay": (
        "41467_2019_13824_MOESM3_ESM.xlsx",
        "2f8df7587bda93f12caa1a1020bdeb52240e80e7a88b855d764dad2fd3b99f68",
    ),
    "surv": (
        "survival_sp",
        "ca0408b1306f688b1518f2c7796edfdcf7d5eefec052e4a6b3db2018aa59d5ad",
    ),
    "person": (
        "pcawg_donor_clinical_August2016_v9_sp",
        "61d8b6df21f3caa33649eb513717d744777bad4ec3c551c705b9fe6b47b55594",
    ),
    "hist": (
        "pcawg_specimen_histology_August2016_v9",
        "9f836b68f209d6bf314e20cde05ba42565d35f48623cc28bad42bd6be431dd74",
    ),
    "spec": (
        "sp_specimen_type",
        "f0ff27c1fd847d9e967caee3d346652cce54852e0b5d594e3006165a83888c2a",
    ),
    "pur": (
        "consensus.20170217.purity.ploidy_sp",
        "96d002c8559c4c63e3e1f2d993330f4386f333020dd73171bf88b56c1fb52b5a",
    ),
    "proj": (
        "project_code_sp",
        "5488328e6b3a15bf3bf7acbc421898ad0b5bc228034313af174cdb051f96a798",
    ),
    "sig": (
        "PCAWG_sub_signatures_in_samples_beta2.20170320.txt",
        "26ec953145e76eb6469c030613c9472730b5e36f2bca4e8120330aeda1d1aa3d",
    ),
}


def fetch(folder, download=False):
    folder = Path(folder)
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    paths = {}
    for k, (name, digest) in FILES.items():
        f = folder / name
        if not f.exists() and download:
            for j in range(3):
                try:
                    with urlopen(
                        (PMC if k == "assay" else XENA) + name, timeout=60
                    ) as stream:
                        b = stream.read(3000000)
                    break
                except OSError:
                    if j == 2:
                        raise
                    time.sleep(2)
            if sha256(b).hexdigest() != digest:
                raise ValueError("Downloaded file changed: " + name)
            with f.open("xb") as out:
                out.write(b)
        if sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed file: " + name)
        paths[k] = f
    return paths


def table(f, spec=False):
    out = {}
    with f.open() as data:
        rows = csv.reader(data, delimiter="\t")
        next(rows)
        for key, *values in rows:
            if key in out and (
                not spec
                or values[0].startswith("Primary")
                or out[key][0].startswith("Primary")
            ):
                raise ValueError("Ambiguous specimen")
            out[key] = values
    return out


def stage(v):
    m = re.match(r"^T([1-4])", v)
    if m:
        return [float(m[1]), float("N1" in v or "N2" in v), float("M1" in v), 1.0, 0.0]
    m = re.fullmatch(r"(IV|III|II|I|[1-4])[ABC]?", v)
    if m:
        return [
            float({"IV": 4, "III": 3, "II": 2, "I": 1}.get(m[1], m[1])),
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    return [0.0, 0.0, 0.0, 0.0, 1.0]


def load(folder, download=False, extend=False):
    files = fetch(folder, download)
    wb = load_workbook(files.pop("assay"), read_only=True, data_only=True)
    try:
        rows = list(wb.worksheets[0].values)[1:]
        rows = [a for a in rows if a[0]]
    finally:
        wb.close()
    d = {k: table(v, k == "spec") for k, v in files.items()}
    if len(rows) != 2519 or len({d["person"][r[0]][0] for r in rows}) != 2519:
        raise ValueError("Unexpected participant count")
    rows = [r for r in rows if d["spec"][r[0]][0].startswith("Primary")]

    def project(r):
        return d["proj"][r[0]][0]

    counts = Counter((r[1], project(r)) for r in rows)
    sides = {}
    for h in sorted({r[1] for r in rows}):
        sizes = sorted(
            [(n, k) for (g, k), n in counts.items() if g == h and n >= 30], reverse=True
        )
        if len(sizes) > 1:
            for j, (_, k) in enumerate(sizes):
                sides[h, k] = int(j != 0)
        elif extend and sizes and not h.startswith(("Lymph", "Myeloid")):
            sides[h, sizes[0][1]] = 2
    out = []
    for r in rows:
        i, h = r[:2]
        proj = project(r)
        if (h, proj) not in sides:
            continue
        patient = d["person"][i]
        a = d["pur"][i]
        sg = np.array(d["sig"][i], float)
        if len(sg) != 48 or min(sg) < 0 or patient[1] not in ("male", "female"):
            raise ValueError("Unexpected covariates")
        alive, death, follow, status, when = d["surv"][i]
        if status != alive or status != patient[2] or d["hist"][i][1] != h:
            raise ValueError("Ambiguous metadata")
        age = float(patient[6] or "nan")
        basic = [
            age,
            float(np.isnan(age)),
            float(patient[1] == "female"),
            float(a[0]),
            float(a[1]),
            float(a[3] == "wgd"),
            np.log1p(sg.sum()),
            np.log1p(r[13]),
        ]
        flags = [float(bool(r[5])), float(r[4] == "ATRX_DAXX_trunc")]
        tumor, host = np.log2([r[9], r[10]])
        if abs(tumor - host - r[11]) > 1e-5:
            raise ValueError("Ratio mismatch")
        event = {"alive": 0, "deceased": 1, "": -1}[status]
        alt = (death if event == 1 else follow) or when
        out.append(
            {
                "project": proj,
                "hist": h,
                "side": sides[h, proj],
                "basic": basic,
                "signature": np.log1p(sg[:39]),
                "flags": flags,
                "stage": stage(d["hist"][i][8]),
                "tumor": tumor,
                "host": host,
                "event": event,
                "time": float(when or 0),
                "alt": float(alt or 0),
            }
        )
    return {k: np.array([r[k] for r in out]) for k in out[0]}
