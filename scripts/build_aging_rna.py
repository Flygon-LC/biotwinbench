"""Rebuild the small aggregate fixture from three public GTEx v8 files.

Run python scripts/build_aging_rna.py DIRECTORY > panel.json from the checkout.
No network, individual records, sample codes or donor codes in the output.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

SUBJECT = "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt"
SAMPLE = "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
MATRIX = "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
SHA256 = {
    SUBJECT: "821bdaff39e7a9a1d166919b3c786724c2b79c2861aeb936a2537a0f59b066f7",
    SAMPLE: "74f6ab4c34ed2648d708a0ae6e6dff324f6c86ea723ae7d1c37d76f5221148f0",
    MATRIX: "ec783825ebebb8ba8525b73cb7ff9577162bc0d2e8a7fdc408283b7639c306fb",
}
SYSTEMS = {
    "Artery - Aorta": "cardiovascular",
    "Brain - Cortex": "neuro_brain",
    "Spleen": "immune_hematopoietic",
    "Liver": "metabolic_hepatic",
    "Kidney - Cortex": "renal",
    "Lung": "pulmonary",
    "Muscle - Skeletal": "musculoskeletal",
    "Colon - Transverse": "gi_microbiome",
    "Skin - Not Sun Exposed (Suprapubic)": "integumentary_sensory",
    "Ovary": "reproductive_germline",
}
GENES = {"CDKN2A": "ENSG00000147889", "CDKN1A": "ENSG00000124762"}
BINS = {"20-29": 0, "30-39": 0, "40-49": 1, "50-59": 2, "60-69": 3}
SPLITS = ("fit", "test")


def split(donor):
    return SPLITS[hashlib.sha256(donor.encode("ascii")).digest()[-1] % 2]


def group_samples(directory, header):
    """Group replicate columns within a single donor, tissue and age band."""
    with (directory / SUBJECT).open() as stream:
        ages = {
            row["SUBJID"]: row["AGE"] for row in csv.DictReader(stream, delimiter="\t")
        }
    with (directory / SAMPLE).open() as stream:
        tissues = {
            row["SAMPID"]: row["SMTSD"]
            for row in csv.DictReader(stream, delimiter="\t")
        }
    if len(set(header)) != len(header):
        raise ValueError("Duplicate sample column")
    groups = defaultdict(lambda: defaultdict(list))
    for col, sample in enumerate(header):
        tissue = tissues[sample]
        donor = "-".join(sample.split("-")[:2])
        age = ages[donor]
        if tissue in SYSTEMS and age in BINS:
            groups[tissue, split(donor), BINS[age]][donor].append(col)
    return groups


def aggregate(tpms, donors):
    """Donor-weighted mean and sample spread on the transformed scale."""
    values = [
        fmean(math.log2(1 + tpms[i]) for i in indices) for indices in donors.values()
    ]
    return {"mean": round(fmean(values), 9), "sd": round(stdev(values), 9)}


def read_markers(stream, n):
    values, ids = {}, {}
    for line in stream:
        gene_id, symbol, rest = line.split(b"\t", 2)
        gene = symbol.decode()
        if gene_id.split(b".")[0].decode() not in GENES.values():
            continue
        if GENES.get(gene) != gene_id.split(b".")[0].decode() or gene in ids:
            raise ValueError("Unexpected gene identity")
        ids[gene] = gene_id.decode()
        tpms = list(map(float, rest.split()))
        if len(tpms) != n or any(x < 0 or not math.isfinite(x) for x in tpms):
            raise ValueError(f"Invalid expression row for {gene}")
        values[gene] = tpms
        if len(ids) == len(GENES):
            break
    if ids.keys() != GENES.keys():
        raise ValueError("Missing expression row")
    return values, ids


def read_inputs(directory):
    for name, digest in SHA256.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected file digest for {name}")
    with gzip.open(directory / MATRIX) as stream:
        if stream.readline().strip() != b"#1.2":
            raise ValueError("Expected GTEx v8 GCT")
        _, n = map(int, stream.readline().split())
        header = stream.readline().decode().rstrip().split("\t")[2:]
        if len(header) != n:
            raise ValueError("Unexpected sample count")
        groups = group_samples(directory, header)
        values, ids = read_markers(stream, n)
    return groups, values, ids


def build(directory):
    groups, values, ids = read_inputs(directory)
    included, excluded = {}, {}
    seen = {s: set() for s in SPLITS}
    for tissue, system in SYSTEMS.items():
        if any(len(groups[tissue, s, i]) < 5 for s in SPLITS for i in range(4)):
            excluded[system] = tissue
            continue
        included[system] = {"tissue": tissue}
        for s in SPLITS:
            rows = []
            for i in range(4):
                donors = groups[tissue, s, i]
                seen[s].update(donors)
                rows.append(
                    {
                        "n": len(donors),
                        **{gene: aggregate(values[gene], donors) for gene in GENES},
                    }
                )
            included[system][s] = rows
    if seen["fit"] & seen["test"]:
        raise ValueError("Donor overlap")
    return {
        "source": "Adult GTEx v8, open access, 2026-12-22",
        "gene_ids": ids,
        "donors": {s: len(seen[s]) for s in SPLITS},
        "bands": ["20–39", "40–49", "50–59", "60–69"],
        "excluded": excluded,
        "systems": included,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(
        json.dumps(
            build(parser.parse_args().directory),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
