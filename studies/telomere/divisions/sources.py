"""Fetch public CLLmap releases locally. No row exports."""

import csv
import gzip
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_divisions import CLUSTER, Cohort

BASE = "https://www.cllmap.org/"
FILES = {
    "participants.txt": (
        "viz/swimmer-plot/data/CLLmap_Knisbacher-participants.txt",
        "e8bdb7135cb08ab74720b7796611177eb77f2b781b4cbe131c0ce65972beabe2",
    ),
    "biospecimens.txt": (
        "viz/swimmer-plot/data/CLLmap_Knisbacher-biospecimens.txt",
        "37138e3575ea51a4d4f671f0935eb06ada8f9c4ad3fdd1407fd2747abe4575e1",
    ),
    "samples.txt": (
        "viz/swimmer-plot/data/CLLmap_Knisbacher-samples.txt",
        "aee92ba06ec77cd7514e03a3ead86a14d40994fd1f5bb2bef044abfc60de6d3d",
    ),
    "comut.tsv": (
        "data/comut_tables/icomut_data.20220413.tsv",
        "96505b6fe41b83f0006a27e43feed78eba9fb4b3e235aa6e117b04b61803b2d4",
    ),
    "rna.gz": (
        "data/downloads/cllmap_rnaseq_tpms_full.tsv.gz",
        "b88c32730ca82a0689949c286ee7a4f9ddcad1fbf604997360c2bd30988e10ba",
    ),
}
GENES = {
    "tcell": "CD28 ICOS LCK ITK",
    "myeloid": "CD14 LST1 S100A8 S100A9",
    "cycling": "MKI67 TOP2A MCM2 MCM5",
    "repair": "MSH2 MSH6 MLH1 RAD51 BRCA1 XRCC1",
    "shelterin": "TERF1 TERF2 POT1 TINF2 ACD",
    "polymerase": "POLE POLE2 POLD1 POLD2 POLD3 POLD4",
    "tert": "TERT",
    "terc": "TERC",
}
STUDIES = ("ICGC", "DFCI", "GCLLSG")


def verify(root, download=False):
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        target = root / name
        if download and not target.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                temp = Path(tmp) / name
                with (
                    urllib.request.urlopen(BASE + url, timeout=120) as response,
                    temp.open("wb") as out,
                ):
                    while block := response.read(1024 * 1024):
                        out.write(block)
                check(temp, digest)
                temp.chmod(0o600)
                os.replace(temp, target)
        check(target, digest)


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Changed CLLmap file " + path.name)


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def unique(rows, key):
    result = {i[key]: i for i in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate key")
    return result


def measurements(root):
    rows = read(root / "participants.txt")
    unique(rows, "participant_id")
    c = unique(read(root / "comut.tsv"), "Samples")
    samples = unique(read(root / "biospecimens.txt"), "sample_id")
    timed = set()
    for s in read(root / "samples.txt"):
        if s["tumor_normal"] != "tumor":
            continue
        b = samples[s["sample_id"]]
        if (
            b["participant_id"] != s["participant_id"]
            or b["collection_days_from_samp"] != "0"
            or b["original_material_type"] != "blood"
        ):
            raise ValueError("Inconsistent specimen timing")
        if s["experimental_strategy"] == "RNAseq":
            timed.add(s["participant_id"])
    wanted = {g for panel in GENES.values() for g in panel.split()}
    expr = {}
    with gzip.open(root / "rna.gz", "rt") as stream:
        header = next(stream).rstrip().split("\t")[2:]
        lookup = {name: k for k, name in enumerate(header)}
        if len(lookup) != len(header):
            raise ValueError("Duplicate RNA profile")
        for line in stream:
            _, name, rest = line.split("\t", 2)
            if name not in wanted:
                continue
            if name in expr:
                raise ValueError("Ambiguous symbol")
            x = np.array(rest.split(), float)
            if len(x) != len(header) or (x < 0).any():
                raise ValueError("Invalid TPM")
            expr[name] = np.log1p(x)
    if set(expr) != wanted:
        raise ValueError("Missing genes")
    for cohort in STUDIES:
        data = []
        for i in rows:
            key = i["participant_id"]
            if (
                i["cohort"] != cohort
                or i["treatment_status_at_samp"] != "Untreated"
                or i["has_rna"] != "Yes"
                or key not in c
                or not all(
                    i[f]
                    for f in (
                        "age_at_reference_sample",
                        "IGHV_mut",
                        "epicmit",
                        "cll_epitype",
                        "expression_cluster",
                    )
                )
                or float(i["ffs_days"] or 0) <= 0
            ):
                continue
            if (
                key not in timed
                or i["gender"] not in ("female", "male")
                or i["IGHV_mut"] not in ("mutated", "unmutated")
                or float(i["os_days"]) <= 0
            ):
                raise ValueError("Incomplete metadata")
            a = c[key]
            if a["CLI_cohort"] != {"ICGC": "0", "DFCI": "2", "GCLLSG": "1"}[cohort]:
                raise ValueError("Cohort mismatch")
            v = {
                "age": float(i["age_at_reference_sample"]),
                "male": int(i["gender"] == "male"),
                "ighv": int(i["IGHV_mut"] == "unmutated"),
                "past": float(i["epicmit"]),
            }
            for f in ["TP53", "ATM", "NOTCH1", "SF3B1", "BIRC3", "POT1"]:
                v[f] = int(float(a["SMG_mutsig_" + f]) > 0)
            for f in ("17p", "11q"):
                v[f] = int(float(a["CN_del_" + f]) > 0)
            for f in ("n-CLL", "m-CLL", "i-CLL", "unclassified"):
                v[f] = int(i["cll_epitype"] == f)
            for f in [
                "EC-u1",
                "EC-u2",
                "EC-i",
                "EC-m1",
                "EC-m2",
                "EC-m3",
                "EC-m4",
                "EC-o",
            ]:
                v[f] = int(i["expression_cluster"] == f)
            for f in ("ffs", "os", "ffs_days", "os_days"):
                v[f] = float(i[f])
            for g in sorted(wanted):
                v["rna_" + g] = expr[g][lookup[key]]
            data.append(v)
        yield {f: np.array([v[f] for v in data], float) for f in data[0]}


def prepare(raw):
    def norm(x):
        sd = x[0].std()
        if sd < 1e-10:
            raise ValueError("Constant development column")
        return [(a - x[0].mean()) / sd for a in x]

    out = [dict(d) for d in raw]
    for key in ["age", "past"] + [k for k in raw[0] if k.startswith("rna_")]:
        for d, x in zip(out, norm([r[key] for r in raw]), strict=True):
            d[key] = x
    for panel, genes in GENES.items():
        values = [np.mean([d["rna_" + g] for g in genes.split()], axis=0) for d in out]
        for d, x in zip(out, norm(values), strict=True):
            d[panel] = x
    return out


def load(root, download=False):
    verify(root, download)
    raw = prepare(list(measurements(Path(root))))
    allowed = set(CLUSTER) | {
        "rna_" + g for panel in GENES.values() for g in panel.split()
    }
    return {
        end: [
            Cohort(
                {k: v for k, v in d.items() if k in allowed}, d[end + "_days"], d[end]
            )
            for d in raw
        ]
        for end in ("ffs", "os")
    }
