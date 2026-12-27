"""Enumerate cross-method rank conflicts in both international study rounds."""

from hashlib import sha256
from io import BytesIO
from itertools import combinations
from statistics import mean
from urllib.request import urlopen

import openpyxl

FILE = "supp_dyu191_ije-2013-11-1173-File008.xlsx"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4681105.1/" + FILE
SHA = "4ae19008e99103c579199e6cb7611409a2a3aba6f7e8b9055bf3d61fa0017bd7"


def scan(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row[0].strip("*"), []).append(row[1:])

    def avg(col):
        vals = [v for v in col if v is not None]
        return mean(vals) if vals else None

    panel = {k: [avg(c) for c in zip(*v, strict=True)] for k, v in grouped.items()}
    # Lab 3 is STELA. The shared qPCR labs across both rounds are 4 through 9.
    panel = {k: v for k, v in panel.items() if None not in v[:2] + v[3:9]}
    reversals = []
    count = agree = 0
    for u, v in combinations(panel, 2):
        count += 1
        a, b = panel[u], panel[v]
        if a[3] < b[3]:
            u, v, a, b = v, u, b, a
        if not all(a[j] > b[j] for j in range(3, 9)):
            continue
        agree += 1
        if all(a[j] < b[j] for j in range(2)):
            r = {
                "higher_q": u,
                "lower_q": v,
                "q_ratio": [a[j] / b[j] for j in range(3, 9)],
                "trf_ratio": [a[j] / b[j] for j in range(2)],
                "stela_ratio": a[2] / b[2] if a[2] and b[2] else None,
            }
            if a[9] is not None and b[9] is not None:
                r["extra_lab"] = [
                    {
                        "mean_ratio": mean(a[j : j + 3]) / mean(b[j : j + 3]),
                        "votes": sum(
                            m > n
                            for m, n in zip(a[j : j + 3], b[j : j + 3], strict=True)
                        ),
                    }
                    for j in (9, 12)
                ]
            reversals.append(r)
    return {
        "eligible": list(panel),
        "pairs": count,
        "unanimous": agree,
        "conflicts": reversals,
    }


def labs(cache, download):
    path = cache / FILE
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urlopen(URL, timeout=60) as r:
            raw = r.read()
    else:
        raise FileNotFoundError(path)
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("changed workbook")
    if not path.exists():
        path.write_bytes(raw)
    sheet = openpyxl.load_workbook(BytesIO(raw), data_only=True).active
    rows = list(sheet.values)
    return [scan(rows[4:14]), scan(rows[19:29])]
