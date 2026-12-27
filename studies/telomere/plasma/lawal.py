"""Lawal et al., doi:10.3324/haematol.2025.288522, Table S1, PDF pp. 2–3.

Complete paired Flow-FISH measurements only. Keep IDs and variant text local
to this parser. Blocks approximate dependence, not verified pedigrees.
"""

import io
import re
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from pypdf import PdfReader

LAWAL_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC13231119.1/2025_288522_LAWAL_SUPPL.pdf"
)
LAWAL_HASH = "a9e4778a4f411ed3dc6a90ae8e2efd7d41d9adf8e35924b047c946696179a2d4"


def _require(ok):
    if not ok:
        raise ValueError("Lawal Table S1 failed a format or completeness check")


def _table(page, index):
    # This pinned PDF places age and sex in separate runs on the same baseline.
    # Use its native text matrices. Do not rely on the order of extraction.
    lines = defaultdict(list)

    def take(text, cm, tm, *_):
        if text.strip():
            _require(np.allclose(cm, (0.24, 0, 0, 0.24, 0, 601.92)))
            x, y = tm[4:6]
            lines[round(y, 2)].append((round(x, 2), "".join(text.split())))

    page.extract_text(visitor_text=take)
    if index == 1:
        heads = dict(lines[293])
        _require(heads.get(1951) == "Lymphocytes" and heads.get(2233) == "Granulocytes")
        _require(dict(lines[344]).get(563) == "FamilyID")
    low, high, n = (-2110, 240, 25) if index == 1 else (-1311, 450, 19)
    rows = [sorted(lines[y]) for y in sorted(lines, reverse=True) if low <= y <= high]
    _require(len(rows) == n)
    for row in rows:
        # Age/sex, ID, pathogenicity, variant, L, G. All fields required.
        cols = defaultdict(list)
        for x, text in row:
            col = sum(x >= cutoff for cutoff in (500, 900, 1260, 1910, 2190))
            cols[col].append(text)
        _require(all(cols[i] for i in range(6)))
        _require(all(len(cols[i]) == 1 for i in (1, 2, 4, 5)))
        age_sex, ident, status, variant, lymph, gran = (
            "".join(cols[i]) for i in range(6)
        )
        match = re.fullmatch(r"(\d+)([*^]?)([MF])", age_sex)
        _require(match is not None and re.fullmatch(r"\d+\.\d+", ident))
        _require(status in ("P", "LP") and variant)
        _require(all(re.fullmatch(r"\d+(?:\.\d+)?", s) for s in (gran, lymph)))
        age, mark, sex = match.groups()
        values = (int(age), int(sex == "F"), float(gran), float(lymph))
        _require(all(np.isfinite(values)) and min(values[0], *values[2:]) > 0)
        yield ident, mark, variant, values


def lawal(root, earliest=False, grouped="merged"):
    """Return [age, female, granulocytes kb, lymphocytes kb] and integer blocks.

    Choose the latest reported visit per participant unless earliest=True.
    Group by prefix OR identical whitespace-normalized variant, transitively.
    grouped="prefix" uses only the printed identifier before the decimal.
    """
    if grouped not in ("merged", "prefix"):
        raise ValueError("Expected merged or prefix grouping")
    path = root / "lawal.pdf"
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != LAWAL_HASH:
        raise ValueError("Unexpected Lawal supplement digest")

    reader = PdfReader(io.BytesIO(blob))
    visits = defaultdict(list)
    for index in (1, 2):
        for ident, mark, variant, values in _table(reader.pages[index], index):
            visits[ident].append((mark, variant, values))
    _require(Counter(map(len, visits.values())) == {1: 38, 3: 2})
    selected, prefixes, variants, serial = [], [], [], []
    for ident, records in visits.items():
        prefix = ident.split(".")[0]
        mark, variant, values = records[0]
        _require(all((m, v, a[1]) == (mark, variant, values[1]) for m, v, a in records))
        _require(len({v[0] for _, _, v in records}) == len(records))
        _require(bool(mark) == (len(records) == 3))
        if mark:
            serial.append((prefix, mark))
        choose = min if earliest else max
        selected.append(choose((v for _, _, v in records), key=lambda v: v[0]))
        prefixes.append(prefix)
        variants.append(variant)
    _require({m for _, m in serial} == {"*", "^"} and serial[0][0] == serial[1][0])
    _require(len(set(prefixes)) == 25 and len(set(variants)) == 20)
    # The paper reports 23 families and 19 variants. Prefixes and labels
    # disagree within one prefix. Merge conservatively without editing labels.
    blocks = np.arange(len(selected))
    for i in range(len(blocks)):
        for j in range(i):
            if prefixes[i] == prefixes[j] or (
                grouped == "merged" and variants[i] == variants[j]
            ):
                blocks[blocks == blocks[i]] = blocks[j]
    unique, inverse = np.unique(blocks, return_inverse=True)
    _require(len(unique) == (19 if grouped == "merged" else 25))
    return np.array(selected, dtype=float), inverse
