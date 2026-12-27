"""Read only anonymized, openly published supplementary Table S1."""

import hashlib
import re
import urllib.request
from io import BytesIO

import numpy as np
from pypdf import PdfReader

FILE = "pone.0113747.s002.pdf"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4237503.1/" + FILE
SHA = "0452a9bbd6fcf45569db861364f238ffe58e97915f7853acfbf412c748706a4f"


def load(cache, download=False):
    path = cache / FILE
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urllib.request.urlopen(URL, timeout=60) as r:
            raw = r.read()
    else:
        raise FileNotFoundError(path)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("supplement hash changed")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    pdf = PdfReader(BytesIO(raw))
    texts = "\n".join(p.extract_text() for p in pdf.pages[:4])
    rows = re.split(r"\n(?=[CP]\d+!)", texts)[1:]
    groups = {}
    for group, n, prefix in [("controls", 70, "C"), ("series", 51, "P")]:
        data = []
        labels = []
        for i in range(1, n + 1):
            v = (
                rows.pop(0)
                .replace("!", " ")
                .replace(",", ".")
                .replace("Umbilical Cord", "U")
                .split()
            )
            if v[0] != prefix + str(i) or v[3] not in ("U", "M", "F"):
                raise ValueError("unexpected record")
            data.append([float(v[j]) for j in (2, 6, 4, 5)])
            labels.append(" ".join(v[8:]))
        groups[group] = (np.array(data), np.array(labels))
    if rows:
        raise ValueError("extra records")
    return groups
