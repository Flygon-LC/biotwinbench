"""Read pinned public physical-telomere tables from three countries."""

import csv
import hashlib
import os
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

FILES = {
    "sturm.csv": (
        "https://ndownloader.figshare.com/files/33207965",
        "d17808caa67130a4758dd681ad033f4ffbcdb8b73b384aaa5c3f0b5451883949",
    ),
    "lee_s1.docx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4669191.1/pone.0144177.s001.docx",
        "3c3c46505e933b8c87e8cb74e22e7c52482acf504cc739cb030b5ffe587da4d1",
    ),
    "lee_s2.docx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4669191.1/pone.0144177.s002.docx",
        "3c74c9b873c98fd6d4985d85bd7a88cb56ed39a30e13bc6a04ac1a67bda51341",
    ),
    "suchanek.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC8035981.1/PMC8035981.1.xml",
        "fc584912a1729c243794d99c4dd4a07332c043b269550751e65667e6afbe32a5",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_cache(folder, download=False):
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
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tf:
                tmp = Path(tf.name)
            try:
                with (
                    urllib.request.urlopen(url, timeout=120) as resp,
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


def parse_sturm(csv_path):
    grouped = defaultdict(lambda: defaultdict(list))
    meta = {}
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            line = r["Cell_Line"].strip()
            if not line:
                continue
            fields = (
                r["Days_Grown"],
                r["Passage"],
                r["Population_Doublings_DI"],
                r["Telomere_Length"],
            )
            if any(v in ("", "NA", "nan", None) for v in fields):
                continue
            day, pas, pdl, ts = (float(v) for v in fields)
            if ts <= 0:
                continue
            key = (
                r["Study_Part"].strip(),
                line,
                r["Replicate_Line"].strip(),
                r["Treatment"].strip(),
            )
            grouped[key][day].append((pas, pdl, ts))
            age_raw = r["Donor_Age"].strip()
            age = None if age_raw in ("", "NA") else float(age_raw)
            female = 1.0 if r["Sex"].strip().lower() == "female" else 0.0
            meta[key] = (age, female)

    trajectories = []
    for key in sorted(grouped):
        by_day = grouped[key]
        if len(by_day) < 3:
            continue
        pts = []
        for d in sorted(by_day):
            rows = by_day[d]
            m = [sum(col) / len(col) for col in zip(*rows, strict=True)]
            pts.append([d, *m])  # [day, passage, pdl, ts]
        part, line, rep, treat = key
        age, female = meta[key]
        trajectories.append(
            {
                "id": f"{part}:{line}:{rep}:{treat}",
                "line": line,
                "treatment": treat,
                "tert": 1 if line == "HEK293" else 0,
                "arrested": treat in ("Contact_Inhibition_21", "Contact_Inhibition_3"),
                "age": age,
                "female": female,
                "points": pts,
            }
        )
    if len({t["line"] for t in trajectories}) != 10:
        raise ValueError("Expected 10 Sturm cell lines")
    return trajectories


def docx_table_rows(docx_path):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(docx_path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    return [
        [" ".join("".join(tc.itertext()).split()) for tc in tr.findall(f".//{ns}tc")]
        for tr in root.findall(f".//{ns}tr")
    ]


def parse_lee_korea(s1_path, s2_path):
    r1 = docx_table_rows(s1_path)
    r2 = docx_table_rows(s2_path)
    if len(r1) != 29 or len(r2) != 29:
        raise ValueError("Unexpected row count in Lee et al. tables")

    p_cols_1 = {name: idx for idx, name in enumerate(r1[0]) if name.startswith("P")}
    p_cols_2 = [(idx, name) for idx, name in enumerate(r2[0]) if name.startswith("P")]

    donors = []
    for d_idx in range(14):
        days_row = r1[2 * d_idx + 1]
        cpdl_row = r1[2 * d_idx + 2]
        tl_row = r2[2 * d_idx + 1]
        ta_row = r2[2 * d_idx + 2]

        label1 = days_row[0].strip()
        label2 = tl_row[0].strip()
        if label1 != label2 or "/" not in label1:
            raise ValueError(f"Donor row mismatch: {label1} vs {label2}")
        age_str, sex_str = label1.split("/")
        age = float(age_str)
        female = 1.0 if sex_str.strip().upper() == "F" else 0.0

        pts = []
        for col2, pname in p_cols_2:
            tl_cell = tl_row[col2].strip()
            ta_cell = ta_row[col2].strip()
            if tl_cell in ("", "-", "ND", "NA"):
                continue
            p_num = float(pname[1:])
            col1 = p_cols_1[pname]
            day = float(days_row[col1].strip())
            cpdl = float(cpdl_row[col1].strip())
            tl_kb = float(tl_cell.split("(")[0].strip())
            ta_rta = float(ta_cell.split("(")[0].strip())
            if tl_kb <= 0 or ta_rta <= 0:
                raise ValueError("Nonpositive TL or TA in Lee et al.")
            pts.append([day, p_num, cpdl, tl_kb, ta_rta])

        if len(pts) < 3 or [int(p[1]) for p in pts[:2]] != [1, 3]:
            raise ValueError("Expected P1 and P3 prefix with follow-up in Lee et al.")
        donors.append(
            {
                "id": f"D{d_idx + 1:02d}",
                "age": age,
                "female": female,
                "points": pts,  # [day, passage, cpdl, tl_kb, ta_rta]
            }
        )
    if sum(len(d["points"]) - 2 for d in donors) != 32:
        raise ValueError("Expected 32 post-P3 readings in Lee et al.")
    return donors


def parse_suchanek_czech(xml_path):
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    tw = root.findall(".//table-wrap")[1]
    trs = [
        [" ".join("".join(c.itertext()).split()) for c in tr]
        for tr in tw.findall(".//tr")
    ]
    if len(trs) != 12:
        raise ValueError("Unexpected row count in Suchanek Table 2")

    lineages = []
    for row in trs[2:]:
        lid = row[0].strip()
        ts_p2 = float(row[1].split("±")[0].strip())
        ts_p7 = float(row[2].split("±")[0].strip())
        pd_p2 = float(row[3].strip())
        pd_p7 = float(row[4].strip())
        pdt_p2 = float(row[5].strip())
        pdt_p7 = float(row[6].strip())
        if ts_p2 <= 0 or ts_p7 <= 0:
            raise ValueError("Nonpositive T/S in Suchanek et al.")
        lineages.append(
            {
                "id": lid,
                "ts_p2": ts_p2,
                "ts_p7": ts_p7,
                "pd_p2": pd_p2,
                "pd_p7": pd_p7,
                "pdt_p2": pdt_p2,
                "pdt_p7": pdt_p7,
            }
        )
    if len(lineages) != 10:
        raise ValueError("Expected 10 lineages in Suchanek et al.")
    return lineages


def read(folder, download=False):
    root = verify_cache(folder, download)
    return (
        parse_sturm(root / "sturm.csv"),
        parse_lee_korea(root / "lee_s1.docx", root / "lee_s2.docx"),
        parse_suchanek_czech(root / "suchanek.xml"),
    )
