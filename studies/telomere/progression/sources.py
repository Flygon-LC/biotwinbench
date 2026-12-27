"""Public source validation. Only aggregate summaries may leave this process."""

import json
import re
import time
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

GDC = "https://api.gdc.cancer.gov/"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7794223.1/41467_2020_20474_MOESM"
FILES = {
    "cdr.xlsx": (
        GDC + "data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
        "ea594c0fbb6731477c7ac511fab449ca9c38b0d42d269591ed9f5c4090e75a5a",
    ),
    "ddr.xlsx": (
        GDC + "data/5dd5a767-8f9f-4579-abee-b1306a4d0ad2",
        "aaa533307fc3e684640da0d54ea2688bbfeea545e17b4d5a9067cf4fc5cf6ef5",
    ),
    "ext7.xlsx": (
        PMC + "7_ESM.xlsx",
        "a2d3cb053455b7f313de0538a09e77adcea1566b7dfbfec56721b3ef7e821951",
    ),
    "ext11.xlsx": (
        PMC + "11_ESM.xlsx",
        "a447c83b91587cffb45e41bc0704148d4f4b64a3450950f393a6ea84a1e9caa6",
    ),
}
DATE_HASH = "36a6aaf060c9684d21215aee37087839324ecf552936d218b7970fc23cdfea8a"


def get(url):
    for trial in range(3):
        try:
            with urlopen(url, timeout=150) as resp:
                return resp.read()
        except OSError:
            if trial == 2:
                raise
            time.sleep(3)


def origins(folder, download):
    path = folder / "icache.json"
    if download and not path.exists():
        values = {}
        for start in (0, 6000):
            q = {
                "filters": json.dumps(
                    {
                        "op": "in",
                        "content": {"field": "project.program.name", "value": ["TCGA"]},
                    }
                ),
                "sort": "submitter_id:asc",
                "fields": "submitter_id,index_date",
                "from": start,
                "size": 6000,
            }
            rows = json.loads(get(GDC + "cases?" + urlencode(q)))["data"]["hits"]
            values.update({r["submitter_id"]: r.get("index_date") for r in rows})
        path.write_text(json.dumps(values))
    d = json.loads(path.read_text())
    if (
        sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
        != "d589213a6ee58902123a04a99109037786b71661d0d5e751213c5b1feda98ac4"
    ):
        raise ValueError("GDC time origins changed")
    return d


def dates(folder, download):
    pairs = []
    ids = set()
    for start in range(0, 11428, 3000):
        f = folder / f"dates{start}.json"
        if not f.exists() and download:
            query = {
                "filters": json.dumps(
                    {
                        "op": "in",
                        "content": {"field": "project.program.name", "value": ["TCGA"]},
                    }
                ),
                "size": 3000,
                "from": start,
                "sort": "submitter_id:asc",
                "fields": "submitter_id,samples.days_to_collection,samples.days_to_sample_procurement,samples.submitter_id,samples.sample_type",
            }
            records = json.loads(get(GDC + "cases?" + urlencode(query)))["data"]["hits"]
            f.write_text(json.dumps(records))
        for row in json.loads(f.read_text()):
            if row["submitter_id"] in ids:
                raise ValueError("Repeated case")
            ids.add(row["submitter_id"])
            for s in row.get("samples", []):
                if (
                    s.get("sample_type") == "Primary Tumor"
                    and s.get("days_to_collection") is not None
                ):
                    pairs.append((s["submitter_id"], s["days_to_collection"]))
    if (
        len(ids) != 11428
        or len(dict(pairs)) != len(pairs)
        or sha256(json.dumps(sorted(pairs)).encode()).hexdigest() != DATE_HASH
    ):
        raise ValueError(
            "GDC sample metadata changed. Check the release before any scoring."
        )
    return dict(pairs)


def primary(code):
    return isinstance(code, str) and code.startswith("TCGA-") and code[13:15] == "01"


def extract(rows, key, cols):
    raw = {}
    counts = Counter()
    for r in rows:
        code = str(r[key]).replace(".", "-")
        if len(code) == 28 and primary(code):
            counts[code[:12]] += 1
            raw[code] = [r[j] for j in cols]
    return {k: v for k, v in raw.items() if counts[k[:12]] == 1}


def stage(s):
    m = re.fullmatch(r"Stage (I|II|III|IV)[ABC]?", str(s))
    return ["I", "II", "III", "IV"].index(m[1]) + 1 if m else None


def load(folder, download=False, landmark=365, *, entry=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        p = folder / name
        if download and not p.exists():
            data = get(url)
            if sha256(data).hexdigest() != digest:
                raise ValueError("File changed")
            p.write_bytes(data)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Check " + name)
    collection = dates(folder, download)
    origin = origins(folder, download)

    def sheet(name, index):
        with closing(
            load_workbook(folder / name, read_only=True, data_only=True)
        ) as wb:
            return list(wb.worksheets[index].values)

    scores = extract(sheet("ext7.xlsx", 0), 0, [4])
    f4 = sheet("ext11.xlsx", 3)
    other = sheet("ext11.xlsx", 4)
    mki = extract(f4, 14, [16])
    stem = extract(f4, 0, [2])
    genes = extract(other, 0, [13])
    pot = extract(other, 24, [26])
    ddr = sheet("ddr.xlsx", 7)[4:]
    if len({r[0] for r in ddr}) != len(ddr):
        raise ValueError("Duplicate DNA")
    dna = {r[1]: [r[i] for i in (34, 5, 28, 41)] for r in ddr if primary(r[1])}
    cdr = sheet("cdr.xlsx", 0)[1:]
    clinical = {r[1]: r for r in cdr}
    if len(clinical) != len(cdr):
        raise ValueError("Duplicate outcomes")
    counts = Counter(atlas=len(cdr), unique_primary_score=len(scores))
    rows = []
    for k in sorted(scores):
        if (
            not all(k in d for d in (mki, stem, genes, pot))
            or k[:15] not in dna
            or k[:12] not in clinical
        ):
            continue
        counts["matched"] += 1
        r = clinical[k[:12]]
        st = stage(r[6])
        if (
            r[2] in ("LGG", "SKCM")
            or st is None
            or r[4] not in ("MALE", "FEMALE")
            or not isinstance(r[3], (int, float))
        ):
            continue
        counts["clinical"] += 1
        v = mki[k] + stem[k] + dna[k[:15]] + scores[k] + genes[k] + pot[k]
        if not all(isinstance(x, (int, float)) and np.isfinite(x) for x in v):
            continue
        counts["measured"] += 1
        if k[:16] not in collection:
            continue
        counts["dated"] += 1
        day = collection[k[:16]]
        if not -30 <= day <= landmark:
            continue
        counts["timely"] += 1
        if (
            r[31] not in (0, 1)
            or not isinstance(r[32], (float, int))
            or r[32] <= (max(day, 0) if entry else landmark)
        ):
            continue
        counts[
            "observed_at_entry"
            if entry
            else ("observed_past_one" if landmark == 365 else "observed_past_half")
        ] += 1
        if origin[k[:12]] != "Diagnosis":
            raise ValueError("Unverified time origin")
        rows.append(
            (
                k,
                r[2],
                [
                    st,
                    r[3],
                    int(r[4] == "MALE"),
                    day,
                    *v,
                    r[31],
                    r[32],
                    r[25] if r[25] in (0, 1) else -1,
                    r[26] if isinstance(r[26], (float, int)) else -1,
                ],
            )
        )
    if not rows:
        raise ValueError(f"Empty selection {counts}")
    a = np.array([z[2] for z in rows], float)
    if not np.isfinite(a).all():
        raise ValueError("Invalid fields")
    return (
        np.array([z[0] for z in rows]),
        np.array([z[1] for z in rows]),
        a,
        dict(counts),
    )
