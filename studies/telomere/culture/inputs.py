"""Read public study tables into line-level summaries. Export only cohort totals."""

import csv
import gzip
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import openpyxl

from biotwinbench.simulators.telomere_culture import mixture

ROOT = Path(__file__).resolve().parents[3]
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10300552.1/"
RAW = "https://raw.githubusercontent.com/"
READS = "https://s3.kopah.uw.edu/dubocd/HPRC_R2_Telomere_Dubocanin_2026/centered_reads_phred20_filtered/pb/"
FILES = {
    "lcl.xlsx": (
        PMC + "mmc2.xlsx",
        "c12297eca82e16ce82f06672a9f3dded43e21443fc79406b30571e93febbc60c",
    ),
    "mmc3.zip": (
        PMC + "mmc3.zip",
        "5b6b3075fcb588644c12cd9fdd1fb53b6a174f2e6b2353bfb1e4c37437262ce3",
    ),
    "pb.csv": (
        RAW
        + "StergachisLab/HPRC-R2-Single-Molecule-Telomere-Analysis/616eac09c5a11998a7c5d0067c71d218a645cdb3/pb_samples.csv",
        "b54bf074b0ccd632392df51967d43f8650a3e4f268db53a2ae441e2f62c76afe",
    ),
    "signatures.txt": (
        RAW
        + "AlexandrovLab/SigProfilerAssignment/236e52b3c68a36fdce9edaca4b3ab4ac626f625b/SigProfilerAssignment/data/Reference_Signatures/GRCh38/COSMIC_v3.2_SBS_GRCh38.txt",
        "1f1178d1e16050d25c3d43cde27b3905d0c36c80ed07c288a4b07b6660fc7c5c",
    ),
}
BATCH = "8e667c248af7a5165f33b69ba4eba81a95c7d38831ff2fe4bc1cb8d1e525e9a6"
SIGS = ("SBS1", "SBS5", "SBS9", "SBS40")


def get(path, url, download, digest=None):
    if path.is_symlink():
        raise ValueError("Refuse symlink")
    if download and not path.exists():
        for i in range(3):
            try:
                with urlopen(url, timeout=120) as f:
                    data = f.read(60000001)
                    if len(data) > 60000000 or len(data) != int(
                        f.headers.get("Content-Length", len(data))
                    ):
                        raise OSError("Size mismatch")
                break
            except OSError:
                if i == 2:
                    raise ValueError("Public download failed") from None
                time.sleep(3)
        if digest and sha256(data).hexdigest() != digest:
            raise ValueError("Source changed")
        with path.open("xb") as f:
            f.write(data)
    if not path.is_file():
        raise ValueError("Incomplete cache")
    h = sha256(path.read_bytes())
    if digest and h.hexdigest() != digest:
        raise ValueError("Checksum mismatch")
    return h.digest()


def files(folder, download=False):
    folder = Path(folder).expanduser().resolve()
    if folder.is_relative_to(ROOT):
        raise ValueError("Cache must be outside checkout")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (folder / "pb").is_symlink():
        raise ValueError("Refuse linked cache")
    (folder / "pb").mkdir(mode=0o700, exist_ok=True)
    for name, (url, h) in FILES.items():
        get(folder / name, url, download, h)
    with (folder / "pb.csv").open() as f:
        ids = {r["sample_id"] for r in csv.DictReader(f)}
    book = openpyxl.load_workbook(folder / "lcl.xlsx", read_only=True, data_only=True)
    try:
        rows = sorted(r for r in book.worksheets[0].values if r[0] in ids)
    finally:
        book.close()
    if len(rows) != 119 or len({v for r in rows for v in r[:3]}) != 357:
        raise ValueError("Check line and family overlap")
    names = [r[0] + ".telo_center.txt.gz" for r in rows]

    def one(name):
        if not re.fullmatch(r"(HG|NA)\d+\.telo_center\.txt\.gz", name):
            raise ValueError("Unexpected name")
        return get(folder / "pb" / name, READS + name, download)

    with ThreadPoolExecutor(max_workers=4) as workers:
        batch = sha256(b"".join(workers.map(one, names))).hexdigest()
    if batch != BATCH:
        raise ValueError("Unexpected read batch")
    return rows, [folder / "pb" / name for name in names]


def mutations(folder, rows):
    with (folder / "signatures.txt").open() as f:
        ref = list(csv.DictReader(f, delimiter="\t"))
    idx = {r["Type"].encode(): i for i, r in enumerate(ref)}
    mat = np.array([[float(r[k]) for k in SIGS] for r in ref])
    if len(idx) != 96:
        raise ValueError("Wrong profiles")
    ids = {r[0].encode(): i for i, r in enumerate(rows)}
    counts = np.zeros((len(rows), 96))
    consistent = counts.copy()
    seen = defaultdict(set)
    comp = bytes.maketrans(b"ACGT", b"TGCA")
    auto = {b"chr" + str(k).encode() for k in range(1, 23)}
    with (
        ZipFile(folder / "mmc3.zip") as data,
        data.open("Data_S1_Mutations/LCL_mutations.csv") as f,
    ):
        if f.readline().split(b",")[10] != b"TRINUC":
            raise ValueError("Context column")
        for line in f:
            col = line.split(b",")
            ident = col[6].rsplit(b"_", 1)[-1]
            if ident not in ids or col[0] not in auto:
                continue
            seen[ident].add(col[6])
            i = ids[ident]
            code = col[10]
            j = idx[code]
            counts[i, j] += 1
            alleles = col[3] + col[4]
            if code[2:5:2] in (alleles, alleles.translate(comp)):
                consistent[i, j] += 1
    if len(seen) != len(rows) or any(len(s) != 1 for s in seen.values()):
        raise ValueError("Ambiguous source key")
    np.testing.assert_array_equal(counts.sum(1), [r[6] for r in rows])
    return counts, consistent, mat


def measures(lines):
    spans = []
    for line in lines:
        fields = line.split(b"\t", 12)
        a, b, length = map(int, fields[9:12])
        if a < 0 < b and b - a == length:
            spans.append((fields[6], (fields[0], fields[1]), b, length))
    freq = Counter(r[0] for r in spans)
    return [(key, b, l) for name, key, b, l in spans if freq[name] == 1]


def summary(data, window=False):
    data = [r for r in data if not window or 12000 <= r[2] <= 20000]
    if len(data) < (100 if window else 200):
        return None
    by = defaultdict(list)
    for key, b, _ in data:
        by[key].append(b)
    ends = [np.median(v) for v in by.values() if len(v) >= (3 if window else 5)]
    if len(ends) < (15 if window else 20):
        return None
    l = np.log([r[2] for r in data])
    return (
        np.log(np.median(ends)),
        np.log(np.median([r[1] for r in data])),
        np.log(len(data)),
        len(ends),
        np.median(l),
        np.percentile(l, 75) - np.percentile(l, 25),
    )


def read(folder, download=False):
    folder = Path(folder).expanduser().resolve()
    roster, paths = files(folder, download)
    counts, clean, mat = mutations(folder, roster)
    measures_all = []
    for p in paths:
        with gzip.open(p, "rb") as f:
            header = f.readline()
            if not header:
                measures_all.append([None, None])
                continue
            if header.split(b"\t")[9:12] != [
                b"centered_query_start",
                b"centered_query_end",
                b"query_length",
            ]:
                raise ValueError("Span columns")
            x = measures(f)
        measures_all.append([summary(x), summary(x, True)])
    base = np.column_stack([[r[3] for r in roster], np.log(counts.sum(1))])
    props = mixture(mat, counts)
    strict = mixture(mat, clean)
    return [pack(measures_all, j, base, props, strict) for j in [0, 1]], (
        int(counts.sum()),
        int(counts.sum() - clean.sum()),
    )


def pack(data, j, base, props, strict):
    ok = np.array([r[j] is not None for r in data])
    x = np.array([r[j] for r in data if r[j] is not None])
    return {
        "y": x[:, 0],
        "pooled": x[:, 1],
        "x": np.column_stack([base[ok], x[:, 2:]]),
        "p": props[ok],
        "strict": strict[ok],
    }
