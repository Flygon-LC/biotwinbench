"""Select published aggregate estimates, without reading any biobank records."""

import re
from contextlib import closing

import numpy as np

from studies.telomere.populations import evaluate as original

FILES = {
    "lee.xml": original.FILES["lee.xml"],
    "4_ESM.xlsx": (
        original.ROOT + "PMC8492471.1/41588_2021_944_MOESM4_ESM.xlsx",
        "0bcec2537b7eea0a01e40c7b0b55a47e78d1b977b84793f827bed80cbd2b109f",
    ),
    "5_ESM.xlsx": (
        original.ROOT + "PMC13083252.1/41588_2026_2567_MOESM5_ESM.xlsx",
        "de93789d572b2d2a89bf00a25d320a64a479cfc9cc5890ce64391cb409c4b891",
    ),
}
PHECODES = {
    "Larynx": 149.4,
    "Stomach": 151,
    "Colorectal": 153,
    "Liver": 155.1,
    "Pancreatic": 157,
    "Lung": 165.1,
    "Breast": 174.11,
    "Cervical": 180.1,
    "Ovarian": 184.11,
    "Prostate": 185,
    "Kidney": 189.11,
    "Bladder": 189.21,
    "Thyroid": 193,
}
BROAD = dict(PHECODES, Liver=155, Breast=174, Kidney=189.1, Bladder=189.2)
SITES = sorted(set(PHECODES) - {"Larynx", "Lung"})
US = ("US", "EUR", "PGS", "residual")


def ratio(s):
    r = re.fullmatch(r"(\d+\.\d+) \((\d+\.\d+) , (\d+\.\d+)\)", s.strip())
    if not r:
        raise ValueError("Unrecognized UK estimate")
    value, lo, hi = np.log([float(x) for x in r.groups()])
    if not np.isfinite([value, lo, hi]).all() or not lo < value < hi:
        raise ValueError("Invalid UK interval")
    return value, (hi - lo) / 3.92


def uk(book, extra=()):
    s, t = book["Supplementary Table 11"], book["Supplementary Table 12"]
    source = {r[2]: r for r in s.values if r[1] == "Cancer"}
    if source["Lung"][7].strip() != "C33":
        raise ValueError("Revisit lung definition")
    selected = {"UK": {}, "MR": {}}
    for row in t.values:
        if row[2] != "Cancer":
            continue
        label = row[3]
        site = {"Ovary": "Ovarian", "Pancreas": "Pancreatic"}.get(label, label)
        if site not in [*SITES, "Lung", *extra]:
            continue
        for k, j, col in [("UK", 8, 5), ("MR", 4, 4)]:
            cases, den = map(int, row[j].split("/"))
            if (
                cases != source["Leukemia" if label == "Leukaemia" else label][col]
                or not 0 < cases < den
                or site in selected[k]
            ):
                raise ValueError(f"Invalid counts or duplicate {site} {k}")
            selected[k][site] = (*ratio(row[j + 1]), cases)
    if any(set(x) != set(SITES) | {"Lung", *extra} for x in selected.values()):
        raise ValueError("Unmatched sites")
    return selected


def us(rows, choice, *, cancer=True):
    phenos = {code: site for site, code in choice.items()}
    out = {k: {} for k in US}
    for r in rows:
        if r[0] not in phenos:
            continue
        site = phenos[r[0]]
        if site in out["US"] or (cancer and r[1] != "Neoplasms"):
            raise ValueError("Phecode conflict")
        for key, col in zip(US, (5, 21, 43, 47), strict=True):
            value, s = map(float, r[col : col + 2])
            n = int(str(r[8 if key == "US" else 24]).replace(",", ""))
            if not np.isfinite([value, s]).all() or s <= 0 or n < 21:
                raise ValueError("Invalid or suppressed study values")
            out[key][site] = (value, s, n)
    if len(out["US"]) != len(choice):
        raise ValueError("Missing sites")
    return out


def panels(folder, download, extra=None):
    extra = extra or {}
    from openpyxl import load_workbook

    folder = original.verify(folder, download, FILES)
    path = folder / "lee.xml"
    a = original.read(path, "tbl1", 2, 1)
    b = original.read(path, "tbl1", 5, 4)
    result = {
        "Korea": original.pooled(a, b),
        "Japan": original.read(path, "tbl3", 2, 1),
    }
    with closing(
        load_workbook(folder / "4_ESM.xlsx", read_only=True, data_only=True)
    ) as book:
        result.update(uk(book, extra))
    with closing(
        load_workbook(folder / "5_ESM.xlsx", read_only=True, data_only=True)
    ) as book:
        rows = list(book["ST4.PheWAS"].values)[3:]
        result.update(us(rows, PHECODES | extra))
        result.update({"broad_" + k: v for k, v in us(rows, BROAD | extra).items()})
    return result
