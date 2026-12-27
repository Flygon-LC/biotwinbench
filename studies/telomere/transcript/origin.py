"""Audit the biological source of archived RNA measurements. Emit counts only."""

import csv
import gzip
import hashlib
from collections import Counter
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pymupdf

from .sources import check, sheet, verify
from .totals import bounds, scatter
from .witness import visible, witness

GEO = ["79636", "121827", "113957-GPL16791", "113957-GPL18573"]
ENA = ["316573", "498531", "454681"]


def urls():
    for label in GEO:
        number = label.split("-")[0]
        name = f"GSE{label}_series_matrix.txt.gz"
        yield (
            name,
            f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE{number[:-3]}nnn/GSE{number}/matrix/{name}",
        )
    for project in ENA:
        yield (
            project + ".tsv",
            f"https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA{project}&result=read_run&fields=run_accession,experiment_accession&format=tsv",
        )


DIGEST = {
    "316573.tsv": "7b2008cb9da513e3746ca2ee96cbb88840a29ff6201fb631af7d13964b7efa6a",
    "454681.tsv": "df7ced5ea77d47cac7e2cb0cb91a0372f3141b4cee6d98861e790e418c1a7400",
    "498531.tsv": "d4df31fe39a2d865f6d6e439d461c0dd96931600790e201c9dd84123f1bd0e43",
    "GSE113957-GPL16791_series_matrix.txt.gz": "3bc804f64d11a99921871d8bcae8d1623b3c9f4f1167fec275fd2c3d0e99b6c5",
    "GSE113957-GPL18573_series_matrix.txt.gz": "2c7a7660e131bed3964fd1d928477f02361f3339dd27ce88f31b213e6af6cc25",
    "GSE121827_series_matrix.txt.gz": "f6f73a4b28a6af583395dc62e8666faed8a19607eebee5b92c32b4b11b22f188",
    "GSE79636_series_matrix.txt.gz": "6354228b30960044ebde0c7cc9bc941f27b1ec6614177464fed4e1edb5258367",
}


def read(path, download):
    table = {}
    records = {}
    for name, url in urls():
        dest = path / name
        check(dest.resolve().parent == path)
        if download and not dest.exists():
            with urlopen(url, timeout=90) as conn:
                raw = conn.read(2_000_000)
        else:
            raw = dest.read_bytes()
        if name.endswith("gz"):
            data = gzip.decompress(raw)
        else:
            data = b"\n".join(sorted(raw.splitlines()))
        check(hashlib.sha256(data).hexdigest() == DIGEST[name])
        if not dest.exists():
            with dest.open("xb") as handle:
                handle.write(raw)
        if name.endswith("gz"):
            rows = [
                r
                for r in csv.reader(data.decode().splitlines(), delimiter="\t")
                if r and r[0].startswith("!Sample_")
            ]
            (acc,) = [r for r in rows if r[0] == "!Sample_geo_accession"]
            for j, k in enumerate(acc[1:], 1):
                check(k not in table)
                info = {
                    r[0][8:]: r[j]
                    for r in rows
                    if r[0] in ("!Sample_source_name_ch1", "!Sample_platform_id")
                }
                info.update(
                    {
                        r[j].split(": ", 1)[0]: r[j].split(": ", 1)[1]
                        for r in rows
                        if r[0] == "!Sample_characteristics_ch1" and ": " in r[j]
                    }
                )
                info["series"] = name.split("_")[0].split("-")[0]
                (info["experiment"],) = [
                    r[j].split("=")[-1]
                    for r in rows
                    if r[0] == "!Sample_relation" and "SRX" in r[j]
                ]
                table[k] = info
        else:
            for rec in csv.DictReader(raw.decode().splitlines(), delimiter="\t"):
                run = rec["run_accession"]
                check(run not in records)
                records[run] = rec["experiment_accession"]
    return table, records


def join(meta, geo, ena):
    grouped = {"Blood": [], "Fibroblast": []}
    used = set()
    runs = set()
    for row in meta:
        gsm, run, age, _, status, label = row[:6]
        if status != "Healthy" or not (
            label.startswith("Blood") or label == "Fibroblast"
        ):
            continue
        check(gsm not in used and run not in runs)
        used.add(gsm)
        runs.add(run)
        info = geo[gsm]
        check(ena[run] == info["experiment"] and float(info["age"]) == age)
        tissue = info["source_name_ch1"]
        if label == "BloodPBMC":
            check(
                tissue == "PBMC"
                and info["series"] == "GSE121827"
                and info["cell type"] in {"Treg", "Tfh", "PD1"}
            )
            key = "Sorted"
        elif label.startswith("Blood"):
            check(
                tissue == "human induced pluripotent stem cells"
                and info["series"] == "GSE79636"
            )
            check(label == "Blood" + info["reprogramming source cell"])
            key = "iPSC"
        else:
            check(info["series"] == "GSE113957" and info["disease"] == "Normal")
            key = info["platform_id"]
        grouped["Fibroblast" if label == "Fibroblast" else "Blood"].append(
            (int(age), key, info)
        )
    return grouped


def compute(folder, download=False):
    path = verify(folder, False)
    with ZipFile(path / "sup.zip") as z:
        meta = sheet(BytesIO(z.read("Supplementary Table 7_Hsieh_.xlsx")))[2:]
    joined = join(meta, *read(path, download))
    blood = joined["Blood"]
    selected = [v for a, k, v in blood if k == "Sorted"]
    people = {v["participantid"] for v in selected}
    check(
        all(
            len({v["age"] for v in selected if v["participantid"] == u}) == 1
            for u in people
        )
    )
    out = {
        "participants_sorted": len(people),
        "cell_types": dict(Counter(v["cell type"] for v in selected)),
        "age_range_sorted": [
            min(int(v["age"]) for v in selected),
            max(int(v["age"]) for v in selected),
        ],
        "visits": dict(Counter(v["visitnumber"] for v in selected)),
        "fibroblast_cell_ids": len({v["cell id"] for _, _, v in joined["Fibroblast"]}),
    }
    with pymupdf.open(path / "paper.pdf") as doc:
        for lab, group in joined.items():
            age = np.array([a for a, _, _ in group])
            key = np.array([k for _, k, _ in group])
            obs, _r, limit, cut = scatter(doc, lab, age)
            entry = {
                "groups": {
                    str(k): [
                        int(sum((key == k) & cond))
                        for cond in [age < 30, (age >= 30) & (age < cut), age >= cut]
                    ]
                    for k in np.unique(key)
                },
                "axis": bounds(age, key, obs, limit, cut, False),
                "overprint": bounds(age, key, obs, limit, cut, True),
            }
            if lab == "Blood":
                entry["witness"] = witness(age, key, obs)
                entry["visible"] = visible(age, key, obs)
            out[lab] = entry
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(compute(sys.argv[1]), indent=2))
