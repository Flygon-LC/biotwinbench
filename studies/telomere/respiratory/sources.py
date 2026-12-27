"""Transform public GEO files locally. Never write sample records into reports."""

import csv
import gzip
import os
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_respiratory import Study, standardize

HERE = Path(__file__).resolve().parent
LOCK = "16c1267ac7242150bd1ec39294509495ca471210f9927f38e756f291ed815d91"
ARRAY = {"27957": "570", "28042": "6480", "93606": "11532"}
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/"
PANELS = {
    "tcell": "CD28 ICOS LCK ITK",
    "myeloid": "CD14 LST1 S100A8 S100A9",
    "cycling": "MKI67 TOP2A MCM2 MCM5",
    "repair": "MSH2 MSH6 MLH1 RAD51 BRCA1 XRCC1",
    "senescence": "CDKN1A CDKN2A SERPINE1 IL6 LMNB1",
    "shelterin": "TERF1 TERF2 POT1 TINF2 ACD",
    "polymerase": "POLE POLE2 POLD1 POLD2 POLD3 POLD4",
}
GENES = set(" ".join(PANELS.values()).split())


def remote(file):
    if file == "norm.gz":
        return BASE + "series/GSE27nnn/GSE27957/suppl/GSE27957_normalized.txt.gz"
    code = file[1:-3]
    if file[0] == "p":
        return BASE + f"platforms/GPL{code[:-3]}nnn/GPL{code}/annot/GPL{code}.annot.gz"
    return (
        BASE
        + f"series/GSE{code[:-3]}nnn/GSE{code}/matrix/GSE{code}_series_matrix.txt.gz"
    )


def fetch(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed plan")
    if folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use a private cache outside the checkout")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for row in (HERE / "sources.sha256").read_text().splitlines():
        digest, file = row.split()
        path = folder / file
        if not path.exists() and download:
            part = path.with_suffix(".part")
            with urlopen(remote(file), timeout=120) as resp, part.open("wb") as out:
                os.chmod(part, 0o600)
                copyfileobj(resp, out)
            if sha256(part.read_bytes()).hexdigest() != digest:
                raise ValueError("Changed download " + file)
            part.replace(path)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed input " + file)


def metadata(path):
    result = {}
    with gzip.open(path, "rt", encoding="latin1") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if not row:
                continue
            if row[0] == "ID_REF":
                break
            if row[0] == "!Sample_characteristics_ch1":
                key = row[1].split(":")[0]
                values = [x.partition(":")[2].strip() for x in row[1:]]
            elif row[0] in [
                "!Sample_geo_accession",
                "!Sample_title",
                "!Sample_description",
            ]:
                key, values = row[0], row[1:]
            else:
                continue
            result[key] = values
    return result


def cases(d, k):
    out = {}
    for i, accession in enumerate(d["!Sample_geo_accession"]):
        if k == "93606":
            if d["disease state"][i].lower() == "control" or not d[
                "!Sample_description"
            ][i].endswith("Timepoint 0"):
                continue
            age, time, status = (
                "age (years)",
                "survival (months)",
                "composite_end_point",
            )
        else:
            if k == "28042" and d["disease status"][i] == "control":
                continue
            age, time, status = (
                "age" if k == "28042" else "age of blood draw",
                "time to outcome",
                "outcome",
            )
        who = d["!Sample_title"][i].split("_")[-1] if k == "27957" else accession
        if who in out:
            raise ValueError("Repeated key")
        a, t, e = [float(d[c][i].split()[0]) for c in (age, time, status)]
        if not np.isfinite([a, t, e]).all() or t < 0 or e not in (0, 1):
            raise ValueError("Missing field")
        out[who] = (a / 10, {"male": 1, "female": 0}[d["gender"][i].lower()], t, int(e))
    if len(out) != {"27957": 45, "28042": 75, "93606": 57}[k]:
        raise ValueError("IPF count")
    return out


def probes(file):
    selected = {}
    with gzip.open(file, "rt", encoding="latin1") as f:
        for line in f:
            r = line.rstrip().split("\t", 3)
            if len(r) >= 3 and r[2] in GENES:
                if r[0] in selected:
                    raise ValueError("Duplicate probe")
                selected[r[0]] = r[2]
    return selected


def rank_probe(vals):
    v = np.asarray(vals, dtype=float)
    valid = np.isfinite(v)
    if valid.mean() < 0.95 or np.ptp(v[valid]) == 0:
        return None
    out = np.zeros(len(v))
    out[valid] = standardize(rankdata(v[valid]))
    return out


def load(folder, k):
    matrix = folder / f"m{k}.gz"
    demo = cases(metadata(matrix), k)
    lookup = probes(folder / f"p{ARRAY[k]}.gz")
    genes = defaultdict(list)
    raw = folder / "norm.gz" if k == "27957" else matrix
    with gzip.open(raw, "rt", encoding="latin1") as f:
        if k != "27957":
            for line in f:
                if line.startswith("!series_matrix_table_begin"):
                    break
        header = next(csv.reader([next(f)], delimiter="\t"))
        if len(set(header)) != len(header) or not demo.keys() <= set(header):
            raise ValueError("Sample mapping")
        cols = [header.index(who) for who in demo]
        for line in f:
            key = line.partition("\t")[0].strip('"')
            if key not in lookup:
                continue
            row = line.rstrip("\n\r").split("\t")
            v = rank_probe(
                [row[i] if row[i] not in ("NA", "null", "") else np.nan for i in cols]
            )
            if v is not None:
                genes[lookup[key]].append(v)
    if GENES != set(genes):
        raise ValueError(f"Missing {GENES - set(genes)}")
    scores = {key: standardize(np.mean(g, axis=0)) for key, g in genes.items()}
    return (
        np.array(list(demo.values())),
        scores,
        {k: len(v) for k, v in sorted(genes.items())},
    )


def study(raw, omit=None):
    base, scores, _ = raw
    panels = []
    for genes in PANELS.values():
        columns = [
            scores[k] * (-1 if k == "LMNB1" else 1) for k in genes.split() if k != omit
        ]
        panels.append(standardize(np.mean(columns, axis=0)))
    return Study(base[:, :2], np.column_stack(panels), base[:, 2], base[:, 3])
