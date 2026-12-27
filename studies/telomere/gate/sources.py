"""Stream-verify pinned public files into memory without retaining full arrays."""

import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

FILES = {
    "sturm.csv": (
        "https://ndownloader.figshare.com/files/33207965",
        "d17808caa67130a4758dd681ad033f4ffbcdb8b73b384aaa5c3f0b5451883949",
    ),
    "lu3.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC6738410.1/aging-11-102173-s003.xlsx",
        "6079db3cadca4af5f2c5007e7a11a777f40759398ccf5dd8f94d98981ef2ea10",
    ),
    "gse268145_matrix.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE268nnn/GSE268145/matrix/GSE268145_series_matrix.txt.gz",
        "ebb87066c5a17b98e564103c67fa399c019333e78a3665a0382397ace4c93205",
    ),
    "gse268145_beta.csv.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE268nnn/GSE268145/suppl/GSE268145_PCN_BetaMatrix2_DNAm.csv.gz",
        "5f25ddc13e501456ae68ea35ef48d0c638527eb28d983dd5a7e5ab6cdc813b9e",
    ),
    "gse227160_matrix.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE227nnn/GSE227160/matrix/GSE227160_series_matrix.txt.gz",
        "a12ed7d4f77ca7c20b5e6ee85140472619b0ed585af8582239a3d37e4e286151",
    ),
}

TITLE_268 = re.compile(
    r"^Cell_BJF_(?:(hTERT)_)?Trajectory_(A|B|DeepSen)_PDL_([0-9.]+)(?:_Replicate_[0-9]+)?$"
)
TITLE_227 = re.compile(
    r"^[0-9]+_(DSF2|DSF3|hBM_MSC1|hBM_MSC2|hAd_MSC1|hAd_MSC2)_(Young|Middle_passaged|RS1|RS2|IRR_SIPS1|IRR_SIPS2|Dox_SIPS1|Dox_SIPS2)$"
)
RS_DOUBLINGS = {"DSF": 65.0, "hBM_MSC": 35.0, "hAd_MSC": 45.0}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_private_cache(folder, download=False):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Use a private cache outside the checkout")
    if download:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not root.is_dir() or (root.stat().st_mode & 0o077):
        raise ValueError("Private mode-0700 cache required")
    for name, (url, expected) in FILES.items():
        target = root / name
        if target.is_symlink():
            raise ValueError("Symlinks not supported")
        if download and not target.exists():
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp_f:
                tmp = Path(tmp_f.name)
            try:
                with (
                    urllib.request.urlopen(url, timeout=300) as resp,
                    tmp.open("wb") as out,
                ):
                    shutil.copyfileobj(resp, out)
                if digest(tmp) != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        if not target.exists() or digest(target) != expected:
            raise ValueError(f"Missing or corrupted {name}")
    return root


def parse_lu_weights(xlsx_path):
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(xlsx_path) as zf:
        sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        shared = ["".join(si.itertext()) for si in sroot.findall(f"{ns}si")]
        wroot = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = []
        for r in wroot.findall(f".//{ns}row")[6:]:
            cells = r.findall(f"{ns}c")
            if len(cells) < 2:
                continue
            v0, v1 = cells[0].find(f"{ns}v"), cells[1].find(f"{ns}v")
            if v0 is None or v1 is None or v0.text is None or v1.text is None:
                continue
            label = shared[int(v0.text)] if cells[0].attrib.get("t") == "s" else v0.text
            rows.append((label.strip(), float(v1.text)))
    if not rows or rows[0][0] != "Intercept":
        raise ValueError("Missing DNAmTL intercept")
    intercept = rows[0][1]
    weights = {k: v for k, v in rows[1:] if k.startswith("cg")}
    if len(weights) != 140:
        raise ValueError("Expected 140 DNAmTL CpG weights")
    return intercept, weights


def parse_sturm(csv_path):
    grouped = defaultdict(lambda: defaultdict(list))
    meta = {}
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            line = r["Cell_Line"].strip()
            if not line:
                continue
            req = (
                r["Days_Grown"],
                r["Passage"],
                r["Population_Doublings_DI"],
                r["DNAmTL"],
                r["PCDNAmTL"],
                r["Telomere_Length"],
            )
            if any(v in ("", "NA", "nan", None) for v in req):
                continue
            vals = [float(v) for v in req]
            if vals[5] <= 0:
                continue
            key = (
                r["Study_Part"].strip(),
                line,
                r["Replicate_Line"].strip(),
                r["Treatment"].strip(),
            )
            day = vals[0]
            grouped[key][day].append(vals[1:])
            age_raw = r["Donor_Age"].strip()
            age = None if age_raw in ("", "NA") else float(age_raw)
            female = 1.0 if r["Sex"].strip().lower() == "female" else 0.0
            meta[key] = (age, female)

    trajectories = []
    for key in sorted(grouped):
        by_day = grouped[key]
        if len(by_day) < 3:
            continue
        days = sorted(by_day)
        pts = []
        for d in days:
            arr = by_day[d]
            m = [sum(col) / len(col) for col in zip(*arr, strict=True)]
            pts.append([d, *m])
        part, line, rep, treat = key
        age, female = meta[key]
        trajectories.append(
            {
                "id": f"{part}:{line}:{rep}:{treat}",
                "part": part,
                "line": line,
                "treatment": treat,
                "tert": 1 if line == "HEK293" else 0,
                "arrested": treat in ("Contact_Inhibition_21", "Contact_Inhibition_3"),
                "age": age,
                "female": female,
                "points": pts,  # [day, passage, pdl, dnamtl, pcdnamtl, ts]
            }
        )
    if len(trajectories) != 65:
        raise ValueError(f"Expected 65 Sturm trajectories, got {len(trajectories)}")
    return trajectories


def parse_gse268145(matrix_path, beta_path, intercept, weights):
    titles = []
    descs = []
    with gzip.open(matrix_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_description"):
                descs = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
    if len(titles) != 66 or len(descs) != 66:
        raise ValueError("Unexpected GSE268145 sample count")
    desc_to_title = dict(zip(descs, titles, strict=True))

    with gzip.open(beta_path, "rt", encoding="utf-8") as f:
        header = [c.strip('"') for c in f.readline().rstrip("\n").split(",")]
        col_idx = np.array(
            [idx - 1 for idx, col in enumerate(header) if idx > 0 and col in weights],
            dtype=int,
        )
        w_vec = np.array([weights[header[idx + 1]] for idx in col_idx], dtype=float)
        if len(col_idx) != 101:
            raise ValueError(f"Expected 101 Lu probes in GSE268145, got {len(col_idx)}")
        coverage = float(np.sum(np.abs(w_vec)) / sum(abs(w) for w in weights.values()))
        sample_scores = {}
        for line in f:
            sid_raw, _, rest = line.partition(",")
            sid = sid_raw.strip('"')
            if sid not in desc_to_title:
                raise ValueError("Unmatched GSE268145 sample key")
            arr = np.fromstring(rest, dtype=float, sep=",")
            vals = arr[col_idx]
            if not np.isfinite(vals).all():
                raise ValueError("Non-finite beta value on selected probe")
            sample_scores[desc_to_title[sid]] = float(intercept + vals @ w_vec)
    if len(sample_scores) != 66:
        raise ValueError("Incomplete GSE268145 matrix rows")

    by_traj = defaultdict(lambda: defaultdict(list))
    deep_sen = []
    for title, score in sample_scores.items():
        m = TITLE_268.match(title)
        if not m:
            raise ValueError(f"Unexpected GSE268145 title: {title}")
        tert_tag, arm, pdl_str = m.groups()
        pdl = float(pdl_str)
        if arm == "DeepSen":
            deep_sen.append((pdl, score))
        else:
            label = ("hTERT_" if tert_tag else "Primary_") + arm
            by_traj[label][pdl].append(score)

    trajectories = []
    for label in ("Primary_A", "Primary_B", "hTERT_A", "hTERT_B"):
        pdls = sorted(by_traj[label])
        pts = [[p, sum(by_traj[label][p]) / len(by_traj[label][p])] for p in pdls]
        trajectories.append(
            {
                "id": label,
                "tert": 1 if label.startswith("hTERT_") else 0,
                "points": pts,  # [pdl, dnamtl]
            }
        )
    deep_mean = sum(s for _, s in deep_sen) / len(deep_sen)
    return {
        "probes_present": len(col_idx),
        "coverage": coverage,
        "trajectories": trajectories,
        "deep_senescence": {
            "pdl": 104.0,
            "n_replicates": len(deep_sen),
            "dnamtl": deep_mean,
        },
    }


def parse_gse227160(matrix_path, intercept, weights):
    titles = []
    gsms = []
    table_gsms = []
    probe_betas = {}
    with gzip.open(matrix_path, "rt", encoding="utf-8") as f:
        in_table = False
        for line in f:
            if not in_table:
                if line.startswith("!Sample_title"):
                    titles = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_geo_accession"):
                    gsms = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!series_matrix_table_begin"):
                    in_table = True
                    hdr = [v.strip('"') for v in f.readline().rstrip("\n").split("\t")]
                    table_gsms = hdr[1:]
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            probe, _, rest = line.partition("\t")
            p_clean = probe.strip('"')
            if p_clean in weights:
                vals = [float(v) for v in rest.rstrip("\n").split("\t")]
                probe_betas[p_clean] = vals

    if len(titles) != 48 or gsms != table_gsms or len(probe_betas) != 140:
        raise ValueError("Unexpected GSE227160 table layout or probe count")

    scores = [intercept] * 48
    for p_clean, vals in probe_betas.items():
        w = weights[p_clean]
        for j, v in enumerate(vals):
            scores[j] += w * v

    grouped = defaultdict(lambda: defaultdict(list))
    for title, sc in zip(titles, scores, strict=True):
        m = TITLE_227.match(title)
        if not m:
            raise ValueError(f"Unexpected GSE227160 title: {title}")
        donor, raw_cond = m.groups()
        cond = (
            "RS"
            if raw_cond.startswith("RS")
            else "IRR_SIPS"
            if raw_cond.startswith("IRR_SIPS")
            else "Dox_SIPS"
            if raw_cond.startswith("Dox_SIPS")
            else raw_cond
        )
        grouped[donor][cond].append(sc)

    donors = []
    for donor in ("DSF2", "DSF3", "hBM_MSC1", "hBM_MSC2", "hAd_MSC1", "hAd_MSC2"):
        ctype = (
            "DSF"
            if donor.startswith("DSF")
            else "hBM_MSC"
            if donor.startswith("hBM_MSC")
            else "hAd_MSC"
        )
        conds = {k: sum(v) / len(v) for k, v in grouped[donor].items()}
        if set(conds) != {"Young", "Middle_passaged", "RS", "IRR_SIPS", "Dox_SIPS"}:
            raise ValueError(f"Missing conditions for {donor}")
        donors.append(
            {
                "donor": donor,
                "cell_type": ctype,
                "rs_doublings": RS_DOUBLINGS[ctype],
                "states": conds,
            }
        )
    return {"probes_present": 140, "donors": donors}


def read(folder, download=False):
    root = ensure_private_cache(folder, download)
    cache_file = root / ".gate_compact_v1.json"
    signature = {k: v[1] for k, v in FILES.items()}
    if cache_file.exists():
        if cache_file.is_symlink():
            raise ValueError("Symlinks not supported")
        cached = json.loads(cache_file.read_text())
        if cached.get("signature") == signature:
            return cached["sturm"], cached["gse268145"], cached["gse227160"]

    intercept, weights = parse_lu_weights(root / "lu3.xlsx")
    sturm = parse_sturm(root / "sturm.csv")
    gse268 = parse_gse268145(
        root / "gse268145_matrix.txt.gz",
        root / "gse268145_beta.csv.gz",
        intercept,
        weights,
    )
    gse227 = parse_gse227160(root / "gse227160_matrix.txt.gz", intercept, weights)
    payload = {
        "signature": signature,
        "sturm": sturm,
        "gse268145": gse268,
        "gse227160": gse227,
    }
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as tf:
        tmp = Path(tf.name)
        json.dump(payload, tf, allow_nan=False)
    os.chmod(tmp, 0o600)
    os.replace(tmp, cache_file)
    return sturm, gse268, gse227
