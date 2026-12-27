"""Load only published summary features for each specimen. Emit no identifiers."""

import csv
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
    "person": (
        "pcawg_donor_clinical_August2016_v9_sp",
        "61d8b6df21f3caa33649eb513717d744777bad4ec3c551c705b9fe6b47b55594",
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


SIDE_A = {"BRCA", "KICH", "KIRC", "KIRP", "HNSC", "UCEC", "STAD", "GBM", "LGG"}


def load(folder, download=False, *, junctions=False, reserve=False, annotations=None):
    files = fetch(folder, download)
    wb = load_workbook(files.pop("assay"), read_only=True, data_only=True)
    try:
        rows = [r for r in list(wb.active.values)[1:] if r[0]]
    finally:
        wb.close()
    d = {k: table(v, k == "spec") for k, v in files.items()}
    if len(rows) != 2519 or len({d["person"][r[0]][0] for r in rows}) != len(rows):
        raise ValueError("Unexpected participant count")
    if reserve and not junctions:
        raise ValueError("reserve requires junction features")
    secondary = (
        [
            r
            for r in rows
            if r[3] == "yes"
            and d["spec"][r[0]][0].startswith(("Metastatic", "Recurrent"))
        ]
        if reserve
        else []
    )
    rows = [r for r in rows if d["spec"][r[0]][0].startswith("Primary")]

    def group(r):
        proj = d["proj"][r[0]][0]
        return proj if junctions else proj + "/" + r[1]

    if junctions:
        rows = [
            r
            for r in rows
            if r[3] == "yes"
            and (group(r).endswith("-US") or not isinstance(r[15], (int, float)))
        ]
    else:
        rows = [r for r in rows if isinstance(r[15], (int, float))]
        if len(rows) != 825:
            raise ValueError("RNA coverage changed")
    counts = Counter(map(group, rows))
    if reserve:
        rows = [r for r in rows if counts[group(r)] < 25] + secondary
    out = []
    for r in rows:
        if not reserve and counts[group(r)] < (25 if junctions else 14):
            continue
        i = r[0]
        project = d["proj"][i][0]
        side = (
            int(project.split("-")[0] not in SIDE_A) if project.endswith("-US") else 2
        )
        if junctions:
            side = (
                0
                if project.endswith("-US")
                else (1 if project.endswith(("-JP", "-CN")) else 2)
            )
        if reserve:
            side = int(not d["spec"][i][0].startswith("Primary"))
        patient = d["person"][i]
        a = d["pur"][i]
        age = float(patient[6] or "nan")
        sg = np.array(d["sig"][i], float)
        if (
            len(sg) != 48
            or min(sg) < 0
            or patient[1] not in ("male", "female")
            or not np.isclose(np.log2(r[9] / r[10]), r[11])
        ):
            raise ValueError("Unexpected covariates")
        if not junctions and (min(r[8], r[15]) < 0 or (r[14] == 0) != (r[15] == 0)):
            raise ValueError("Invalid RNA signal")
        out.append(
            # Additional outcomes are joined only for the separate annotation study.
            {
                "g": group(r),
                **({"annotations": annotations[i]} if annotations is not None else {}),
                "side": side,
                "core": [
                    age,
                    float(np.isnan(age)),
                    float(patient[1] == "female"),
                    float(a[0]),
                    float(a[1]),
                    float(a[3] == "wgd"),
                    np.log1p(sg.sum()),
                    np.log1p(r[13]),
                    float(bool(r[5])),
                    float(r[4] == "ATRX_DAXX_trunc"),
                    *([] if junctions else [np.log1p(r[12])]),
                ],
                "signatures": np.log1p(sg[:39]),
                "dna": np.log2(r[9:11]),
                **(
                    {
                        "events": r[12],
                        "variant": [
                            float(v) if isinstance(v, (float, int)) else np.nan
                            for v in r[17:26]
                        ],
                    }
                    if junctions
                    else {"rna": np.log1p(100 * r[15]), "other": np.log1p(r[8])}
                ),
            }
        )
    return {k: np.asarray([r[k] for r in out]) for k in out[0]}
