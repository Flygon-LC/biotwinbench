"""Independent name-based checks for two published joins plus a disease shift."""

import csv
from collections import Counter

import numpy as np
from openpyxl import load_workbook


def records(path, table, start):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        stream = book[table].iter_rows(min_row=start, values_only=True)
        names = next(stream)
        out = {}
        for row in stream:
            if not row[0]:
                continue
            if row[0] in out:
                raise ValueError("Repeated record")
            out[row[0]] = dict(zip(names, row, strict=True))
        return out
    finally:
        book.close()


def uk_values(t, b, g, a):
    event = [b["number of " + k] for k in ["SV", "SNVs", "indels", "CNAs"]]
    tech = [
        a[tag + " " + field]
        for tag in ("Tumor", "Normal")
        for field in ("Mean coverage", "Percent AT dropout", "Percent GC dropout")
    ]
    x = [
        *np.log1p(event[:2]),
        *tech,
        *np.log1p(event[2:]),
        int(g["Selected_Mutation_status"] == "Mutated"),
    ]
    return x, [
        t["Tumour_tel_content_TelomereHunter"],
        t["Normal_tel_content_TelomereHunter"],
        g["SBS9"],
    ]


def uk(paths, d):
    t = records(paths["uk"], "EDfig8a", 1)
    a, b, g = [records(paths["clinical"], "Table S" + k, 2) for k in ["2", "3", "26"]]
    keys = [i for i in sorted(t) if b[i]["number of SV"] != "NA"]
    x, v = zip(*(uk_values(t[i], b[i], g[i], a[i]) for i in keys), strict=True)
    verify(d, x, v)
    raw = [g[i]["Sanger Sequencing"] for i in keys]
    np.testing.assert_array_equal(d["sanger"], [v is not None for v in raw])
    return np.array([v if isinstance(v, (int, float)) else np.nan for v in raw])


def verify(d, x, measurements):
    y, n, z = np.asarray(measurements, float).T
    if min(z) < 0 or max(z) > 1:
        raise ValueError("Check exposure units")
    for k, r in [("x", x), ("y", np.log(y)), ("normal", np.log(n)), ("z", z)]:
        np.testing.assert_allclose(d[k], r, rtol=1e-12, atol=1e-12)


def named(path):
    with path.open() as f:
        rows = csv.DictReader(f, delimiter="\t")
        key = rows.fieldnames[0]
        out = {}
        for r in rows:
            i = r.pop(key)
            if i in out and (
                "dcc_specimen_type" not in r
                or any(
                    v["dcc_specimen_type"].startswith("Primary") for v in (r, out[i])
                )
            ):
                raise ValueError("Duplicate specimen")
            out[i] = r
    return out


def pcawg(paths, d, exposures=None):
    t = records(paths["assay"], "Supplementary_Table_1.txt", 1)
    proj, spec, person, pur, hist, sig = [
        named(paths[k]) for k in ["proj", "spec", "person", "pur", "hist", "sig"]
    ]
    seen = set()
    excluded = Counter()
    for spain in (True, False):
        xs, measurements = [], []
        project, kind = ("CLLE-ES", "Lymph-CLL") if spain else ("MALY-DE", "Lymph-BNHL")
        for i, r in sorted(t.items()):
            if (
                r["histology_abbreviation"] != kind
                or proj[i]["dcc_project_code"] != project
            ):
                continue
            if not spec[i]["dcc_specimen_type"].startswith("Primary"):
                excluded["not_primary"] += 1
                continue
            if r["SV_data_available"] != "yes" or i not in sig:
                excluded["missing"] += 1
                continue
            p = person[i]
            y, n = r["tel_content_tumor"], r["tel_content_control"]
            total = sum(map(float, sig[i].values()))
            if total <= 0 or min(y, n) <= 0:
                excluded["unusable"] += 1
                continue
            if p["_PATIENT"] in seen:
                excluded["duplicate"] += 1
                continue
            seen.add(p["_PATIENT"])
            x = list(np.log1p([r["breakpoints"], total]))
            if spain:
                stage = hist[i]["tumour_stage"]
                x.extend(
                    [
                        float(p["donor_age_at_diagnosis"]),
                        p["donor_sex"] == "male",
                        stage == "B",
                        stage == "C",
                        float(pur[i]["purity"]),
                        float(pur[i]["ploidy"]),
                    ]
                )
            xs.append(x)
            if exposures is not None:
                exposures["spain" if spain else "germany"].append(
                    [float(v) / total for v in sig[i].values()]
                )
            measurements.append([y, n, float(sig[i]["Signature_9"]) / total])
        if spain:
            verify(d, xs, measurements)
            if excluded:
                raise ValueError("Spanish join")
    y, n, z = np.array(measurements, float).T
    if len(z) + sum(excluded.values()) != 100:
        raise ValueError("Check German coverage")
    return {
        "x": np.asarray(xs),
        "y": np.log(y),
        "normal": np.log(n),
        "z": z,
        "g": np.arange(len(y)),
        "status": np.zeros(len(y)),
    }, dict(excluded)
