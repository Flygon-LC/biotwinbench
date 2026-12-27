"""Read three public studies locally. Do not export pair keys or sample records."""

import csv
import gzip
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.request import urlopen

import numpy as np

CH = "GSE14520-GPL3921_series_matrix.txt.gz"
SG = "GSE76427_series_matrix.txt.gz"
CL = "GSE14520_Extra_Supplement.txt.gz"
TC = "LIHC.gz"
PIN = {
    CH: "03e1c64abf40f9fd09d52870efdcb23bb4a2ca7582810fe27cacdf83fefe1a60",
    SG: "43050cc3e7740e7d4ce10e374f37f1f30c8119bef01c8f04dcd0dfe78db8ae8d",
    CL: "e3fbd984c2667e3656e75b6f8380977b919d0eff2e8949ae3610c45304ecd4bf",
    "GPL3921.annot.gz": "72ddaac9e503b262b8389298820eaa84dd5d520754a83cc653cc81f51d83405e",
    "GPL10558.annot.gz": "c914fdbe1130906ce3b9c97f5a75280591c89c617c168fb687c641f683e76b45",
    TC: "0428c83e1fab78b0a58d65c22ed9cac37b8e48c53d7a32c155b81eb729184242",
}


def url(name):
    if name == TC:
        return "https://tcga.xenahubs.net/download/TCGA.LIHC.sampleMap/HiSeqV2.gz"
    k = name.split(".")[0].split("_")[0].split("-")[0]
    kind, sub = (
        ("platforms", "annot")
        if k.startswith("GPL")
        else ("series", "suppl" if "_series_matrix" not in name else "matrix")
    )
    return f"https://ftp.ncbi.nlm.nih.gov/geo/{kind}/{k[:-3]}nnn/{k}/{sub}/{name}"


def verify(folder, download=False, pins=PIN):
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)

    def get(name):
        f = folder / name
        if download and not f.exists():
            for trial in range(3):
                try:
                    with urlopen(url(name), timeout=420) as g:
                        data = g.read(180 * 1024 * 1024)
                    break
                except OSError:
                    if trial == 2:
                        raise
                    time.sleep(2)
            if sha256(data).hexdigest() != pins[name]:
                raise ValueError("Source changed " + name)
            with f.open("xb") as g:
                g.write(data)
        if sha256(f.read_bytes()).hexdigest() != pins[name]:
            raise ValueError("Cache mismatch " + name)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, pins))


def annotation(path):
    a = {}
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith(("!", "#", "^", "ID\t")):
                continue
            p, _, s, *_ = line.split("\t")
            if s and s != "---" and " " not in s and "/" not in s:
                if p in a:
                    raise ValueError("Duplicate probe")
                a[p] = s
    return a


def read(folder, name):
    ann = (
        {}
        if name == TC
        else annotation(
            folder / ("GPL3921.annot.gz" if name == CH else "GPL10558.annot.gz")
        )
    )
    labels = []
    values = defaultdict(list)
    with gzip.open(folder / name, "rt", errors="replace") as g:
        f = csv.reader(g, delimiter="\t")
        if name != TC:
            for row in f:
                if not row:
                    continue
                if row[0] == "!Sample_characteristics_ch1":
                    labels.append(row[1:])
                if row[0] == "!Sample_geo_accession":
                    ids = row[1:]
                if row[0] == "!series_matrix_table_begin":
                    break
        samples = next(f)[1:]
        if len(set(samples)) != len(samples) or (name != TC and ids != samples):
            raise ValueError("Matrix alignment")
        for row in f:
            if not row or row[0].startswith("!"):
                continue
            symbol = row[0] if name == TC else ann.get(row[0])
            if symbol:
                if "" in row[1:]:
                    continue  # Use only complete probes.
                v = np.asarray(row[1:], float)
                if len(v) != len(samples):
                    raise ValueError("Probe size")
                if np.isfinite(v).all():
                    values[symbol].append(v)
    if name == "GSE36376_series_matrix.txt.gz":
        keep = np.array([v == "tissue: liver tumor" for v in labels[0]])
        if keep.sum() != 240:
            raise ValueError("Wrong tumor selection")
        return {k: np.median(g, axis=0)[keep] for k, g in values.items()}, []
    pairs = defaultdict(lambda: [[], []])
    meta = {}
    if name == CH:
        with gzip.open(folder / CL, "rt", encoding="latin1") as g:
            fields = list(csv.DictReader(g, delimiter="\t"))
        archive = {r["Affy_GSM"]: r for r in fields}
        if len(archive) != len(fields):
            raise ValueError("Duplicate supplement record")
    for i, k in enumerate(samples):
        if name == TC:
            pid = k[:12]
            kind = {"01": 0, "11": 1}.get(k[13:15])
        elif name == CH:
            r = archive[k]
            pid = r["ID"]
            kind = {"Tumor": 0, "Non-Tumor": 1}.get(r["Tissue Type"])
            if kind == 0:
                meta[pid] = (
                    r["Age"],
                    r["Gender"],
                    r["BCLC staging"],
                    r["TNM staging"],
                    r["Survival months"],
                    r["Survival status"],
                    r["Recurr months"],
                    r["Recurr status"],
                )
        else:
            d = dict(v[i].split(": ", 1) for v in labels if ": " in v[i])
            pid = d["patient id"]
            kind = {
                "primary hepatocellular carcinoma tumor": 0,
                "adjacent non-tumor liver tissue": 1,
            }[d["tissue"]]
            if kind == 0:
                meta[pid] = (
                    d["age (years)"],
                    d["gender (1=m, 2=f)"],
                    d["bclc_staging"],
                    d["tnm_staging_clinical"],
                    d["duryears_os"],
                    d["event_os"],
                    d["duryears_rfs"],
                    d["event_rfs"],
                )
        if kind is not None and pid and pid not in [".", "NA"]:
            pairs[pid][kind].append(i)
    matched = [k for k, (t, a) in pairs.items() if len(t) == len(a) == 1]
    idx = np.array([[t[0] for t in pairs[k]] for k in matched])
    genes = {
        s: (z[0] if len(z) == 1 else np.median(z, axis=0))[idx]
        for s, z in values.items()
    }
    return genes, [meta[k] for k in matched] if name != TC else []


def clinical(records, recurrence, years):
    rows = []
    for i, r in enumerate(records):
        age, sex, b, t = r[:4]
        duration, event = r[6:8] if recurrence else r[4:6]
        if (
            any(k in ("", ".", "NA") for k in (age, sex, b, t, duration, event))
            or float(duration) <= 0
        ):
            continue
        rows.append(
            [
                i,
                float(age),
                {"1": 1, "2": 0, "M": 1, "F": 0}[sex],
                ["0", "A", "B", "C"].index(b),
                {"I": 1, "II": 2, "III": 3}[t.rstrip("ABC")],
                float(duration) / (1 if years else 12),
                int(event),
            ]
        )
    v = np.array(rows)
    if not np.isin(v[:, -1], [0, 1]).all() or not np.isfinite(v).all():
        raise ValueError("Invalid clinical rows")
    return v[:, 0].astype(int), v[:, 1:5], v[:, 5], v[:, 6]
