"""Build local numeric trajectories from pinned public study tables."""

import csv
import gzip
import hashlib
import io
import itertools
import re
from collections import defaultdict
from urllib.request import urlretrieve

import numpy as np

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/"
SOURCES = {
    "study.csv": (
        "https://ndownloader.figshare.com/files/33207965",
        "d17808caa67130a4758dd681ad033f4ffbcdb8b73b384aaa5c3f0b5451883949",
    ),
    "179848.mat.gz": (
        GEO + "GSE179nnn/GSE179848/matrix/GSE179848_series_matrix.txt.gz",
        "8b302f2fb4e07b884d54f1fccdad70b3faa112fd4a1ff0fdb91e93dd657c5a65",
    ),
    "tpm.gz": (
        GEO + "GSE179nnn/GSE179848/suppl/GSE179848_txi_gene_abundance.csv.gz",
        "c9b878f199da886f8891d9902b7097d17f3274f6924df5a2ceea85e1d24e85ce",
    ),
}
for name, digest in [
    (
        "GSE63577_counts_rpkm_exvivo_jenage_data.xls.gz",
        "48b525e052a5cb17f157b875cb466cc9603b706ef6e94358e83079ef84ca5375",
    ),
    (
        "GSE63577_exVivo_counts_RPKMs_II.xls.gz",
        "e37fc2da3cce72cabe5c03ef9eab88cfb07945cdc231ffc1e94202a98a96a2a3",
    ),
    (
        "GSE175533_hTERT.RS.RIS.CD.TPM_table.xlsx",
        "29e250e8056e821db648959502f0bb0cf35c62ee27686ff465a5460082012496",
    ),
]:
    study = name.split("_")[0]
    SOURCES[name] = (f"{GEO}{study[:-3]}nnn/{study}/suppl/{name}", digest)

PANELS = {
    "shelterin": "TERF1 TERF2 TERF2IP POT1 TINF2 ACD",
    "polymerase": "POLE POLE2 POLD1 POLD2 POLD3 POLD4",
    "repair": "MSH2 MSH6 MLH1 PMS2 RAD51 BRCA1 XRCC1",
    "senescence": "CDKN1A CDKN2A SERPINE1 GLB1 IL6 LMNB1",
    "cycling": "MKI67 TOP2A PCNA MCM2 MCM5",
}
GENES = set(" ".join(PANELS.values()).split())
PHYSICAL = ("Telomere_Length", "DNAmSen", "Doubling_Rate_DI")


def checked(folder, download=False):
    for file, (url, digest) in SOURCES.items():
        p = folder / file
        if download and not p.exists():
            urlretrieve(url, p)
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source bytes for {file}")


def abundance(rows, gene_col, start):
    header = next(rows)
    genes = {}
    for row in rows:
        if row[gene_col] in GENES:
            sym = row[gene_col]
            if sym in genes:
                raise ValueError(f"Duplicate gene: {sym}")
            a = np.asarray(row[start:], float)
            if not np.isfinite(a).all() or np.any(a < 0):
                raise ValueError(f"Bad expression: {sym}")
            genes[sym] = np.log2(1 + a) * (-1 if sym == "LMNB1" else 1)
    if GENES - genes.keys():
        raise ValueError(f"Missing: {GENES - genes.keys()}")
    scores = np.stack(
        [
            np.mean([genes[g] for g in panel.split()], axis=0)
            for panel in PANELS.values()
        ],
        axis=1,
    )
    return list(zip(header[start:], scores.tolist(), strict=True))


def sturm(folder, include_unsequenced=False):
    with gzip.open(folder / "tpm.gz", "rt") as f:
        pairs = abundance(csv.reader(f), 0, 1)
    rna = {int(name.split("_")[0]): values for name, values in pairs}
    if len(rna) != len(pairs):
        raise ValueError("Duplicate RNA ID")
    # Characteristics occur in different rows when a sample lacks a field.
    with gzip.open(folder / "179848.mat.gz", "rt") as f:
        fields = [
            r[1:]
            for r in csv.reader(f, delimiter="\t")
            if r and r[0] == "!Sample_characteristics_ch1"
        ]
    annotations = {}
    for col in zip(*fields, strict=True):
        d = dict(v.split(": ", 1) for v in col if ": " in v)
        key = int(d["rnaseq_sampleid"])
        if key in annotations:
            raise ValueError("Duplicate sample annotation")
        annotations[key] = d

    series = defaultdict(list)
    used = set()
    with (folder / "study.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            part, line, condition, rep = (
                row[x]
                for x in ("Study_Part", "Cell_Line", "Treatment", "Replicate_Line")
            )
            if (
                part
                not in (
                    ("1", "2", "3", "4") if include_unsequenced else ("2", "3", "4")
                )
                or not line.startswith("hFB")
                or condition.startswith("Contact")
            ):
                continue
            values = None
            if row["RNAseq_ID"] not in ("", "NA"):
                i = int(row["RNAseq_ID"])
                a = annotations[i]
                if (
                    i in used
                    or a["study_sample_id"] != row["Sample"]
                    or a["inhouse_cell_line_name"] != line
                    or float(a["passage"]) != float(row["Passage"])
                ):
                    raise ValueError("Unmatched or duplicated RNA sample")
                used.add(i)
                values = rna[i]
            series[line, part, condition, rep].append(
                {
                    "p": int(row["Passage"]),
                    "day": float(row["Days_Grown"]),
                    "div": float(row["Population_Doublings_DI"]),
                    "rna_id": i if values is not None else None,
                    "assays": [
                        None if row[k] in ("", "NA") else float(row[k])
                        for k in PHYSICAL
                    ],
                    "rna": values,
                }
            )
    if len(used) != 298:
        raise ValueError("RNA sample count changed")
    out = []
    for (line, part, condition, _), visits in sorted(series.items()):
        if not include_unsequenced and not any(v["rna"] for v in visits):
            continue
        if any(
            x["p"] >= y["p"] or x["day"] >= y["day"]
            for x, y in itertools.pairwise(visits)
        ):
            raise ValueError("Invalid chronology")
        out.append(
            {
                "line": line,
                "part": part,
                "control": condition.startswith("Control"),
                "visits": visits,
            }
        )
    return out


def external(folder):
    from python_calamine import CalamineWorkbook

    groups = defaultdict(list)
    for file in SOURCES:
        if not file.startswith("GSE"):
            continue
        if file.startswith("GSE63577"):
            with gzip.open(folder / file, "rb") as f:
                book = CalamineWorkbook.from_filelike(io.BytesIO(f.read()))
            pairs = abundance(iter(book.get_sheet_by_name("RPKM").iter_rows()), 1, 4)
            for sample, values in pairs:
                hit = re.fullmatch(r"(HFF|MRC_5)_PD(\d+)_\d", sample.strip())
                if hit:
                    groups[hit[1], int(hit[2])].append(values)
        else:
            book = CalamineWorkbook.from_path(str(folder / file))
            rows = book.get_sheet_by_name("RS_TC_raw_TPM").iter_rows()
            for sample, values in abundance(iter(rows), 0, 1):
                day = int(re.fullmatch(r"PDL(\d+)(?:_TP\d+)?_[ABC]", sample)[1])
                groups["WI38", day].append(values)
    if len(groups) != 20 or any(len(rows) != 3 for rows in groups.values()):
        raise ValueError("Incomplete external triplicates")
    return {
        line: [
            np.mean(groups[k], axis=0).tolist() for k in sorted(groups) if k[0] == line
        ]
        for line in ("HFF", "MRC_5", "WI38")
    }
