"""Parse the four supplied study tables, returning only the requested variables."""

import re
from io import BytesIO
from math import isfinite
from xml.etree import ElementTree
from zipfile import ZipFile

import openpyxl
from pypdf import PdfReader


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def text(node):
    return " ".join("".join(node.itertext()).split())


def table(folder, article, label, n, width, headings):
    wraps = ElementTree.parse(folder / (article + ".xml")).iter("table-wrap")
    found = [t for t in wraps if text(t.find("label")) == label]
    check(len(found) == 1, "Expected one XML table")
    t = found[0]
    check(
        [text(c) for c in t.findall(".//thead/tr/th")] == headings,
        "XML column mismatch",
    )
    rows = [[text(c) for c in row] for row in t.find(".//tbody")]
    check(len(rows) == n and all(len(r) == width for r in rows), "XML dimensions")
    return rows


def index(rows):
    d = {r[0]: r for r in rows}
    check(
        len(d) == len(rows)
        and all(isinstance(k, str) and k.strip() == k and k for k in d),
        "Duplicate or invalid sample key",
    )
    return d


def number(x):
    check(
        isinstance(x, (int, float))
        or isinstance(x, str)
        and re.fullmatch(r"\d+(?:\.\d+)?", x),
        "Expected numeric value",
    )
    x = float(x)
    check(isfinite(x) and x > 0, "Expected finite positive measurement")
    return x


def kb(x):
    if x in ("ND", "NSQ"):
        return None
    check(x.endswith(" kb"), "Unexpected telomere length unit")
    return number(x[:-3])


def sheet(wb, name, fields, n):
    rows = wb[name].values
    check(next(rows) == tuple(fields.split()), "Unexpected sheet headers")
    result = index(list(rows))
    check(len(result) == n, "Unexpected sheet size")
    return result


def plasma_tables(folder):
    columns = ["Lymph1", "Gran2", "B3", "CD45RA + 4"]
    dc = index(
        table(
            folder,
            "13639019",
            "Table 1",
            12,
            12,
            [
                "ID",
                "Age",
                "Sex",
                "Telomere Length by Q-FISH",
                "Telomere age-matched %ile",
                "Mutation",
            ]
            + columns * 2,
        )
    )
    marrow = index(
        table(
            folder,
            "13639019",
            "Table 2",
            9,
            5,
            ["ID", "Age", "Sex", "Condition", "Mutation"],
        )
    )
    with ZipFile(folder / "plasma.zip") as z:
        check(
            z.namelist().count("Source_Data.xlsx") == 1, "Workbook missing or ambiguous"
        )
        wb = openpyxl.load_workbook(
            BytesIO(z.read("Source_Data.xlsx")), read_only=True, data_only=True
        )
    try:
        sup = sheet(
            wb,
            "Sup_Figure_3A",
            "Sample_ID CDTA Condition Age Sex Mutation Full_Mutation",
            12,
        )
        b = sheet(wb, "Figure_4B", "Sample_ID CDTA Category", 24)
        c = sheet(wb, "Figure_4C", "Sample_ID CDTA Age Category", 28)
    finally:
        wb.close()
    check(
        dc.keys() == sup.keys() == {k for k, r in b.items() if r[2] == "DC"},
        "DC key mismatch",
    )
    check(
        marrow.keys()
        == {k for k, r in b.items() if r[2] == "Non_DC_BMF"}
        == {k for k, r in c.items() if r[3] == "Non_DC_BMF"},
        "Marrow key mismatch",
    )
    check(
        not (dc.keys() & c.keys()) and b.keys() - dc.keys() <= c.keys(),
        "Unexpected figure overlap",
    )
    for k in b.keys() & c.keys():
        check(b[k][1] == c[k][1] and b[k][2] == c[k][3], "Figure 4B/4C disagreement")

    def base(r):
        check(r[2] in ("M", "F"), "Unknown sex")
        return {
            "age": number(r[1]),
            "male": int(r[2] == "M"),
            "plasma": number(b[r[0]][1]),
            "tl": None,
        }

    def normalize(s):
        return re.sub("[^A-Z0-9]", "", s.upper())

    cases, others = [], []
    for k, r in dc.items():
        row = base(r)
        _, cdta, group, age, sex, genes, mutation = sup[k]
        check(
            group == "DC" and age == row["age"] and sex == r[2],
            "DC demographic mismatch",
        )
        check(
            round(row["plasma"], 8) == cdta,
            "DC CDTA disagrees beyond published rounding",
        )
        check(
            normalize(mutation) == normalize(r[11])
            and all(g in mutation.upper() for g in genes.split("_")),
            "DC mutation mismatch",
        )
        check(
            genes in ("RTEL1", "TERT", "DKC1", "RTEL1_TERT", "TERT_NPM1_NHP2"),
            "DC gene label",
        )
        # First listed gene is a grouping convention. Preserve the complete source label.
        row.update(
            gene=genes.split("_")[0],
            gene_source=genes,
            tl=kb(r[3]),
            gran=kb(r[4]),
            bcell=kb(r[5]),
            naive=kb(r[6]),
        )
        cases.append(row)
    for k, r in marrow.items():
        row = base(r)
        check(c[k][2] == row["age"], "Marrow age mismatch")
        others.append(row)
    return cases, others


def estimate(s):
    match = re.fullmatch(r"(\d+\.\d+) \(± ?\d+\.\d+\)", s)
    check(match, "Expected estimate and standard error")
    return number(match[1])


def women(folder):
    carriers = index(
        table(
            folder,
            "5790533",
            "Table 1",
            28,
            10,
            [
                "Sample ID",
                "Age",
                "Race",
                "BMI",
                "Current smoking status",
                "Menstrual Status",
                "Mutation Status",
                "10-year risk",
                "Telomeric cfDNA level (± S.E.)",
                "Relative telomere length (± S.E.)",
            ],
        )
    )
    pages = PdfReader(folder / "5790533.pdf").pages
    texts = [" ".join(p.extract_text().split()) for p in pages]
    tables = [t for t in texts if t.startswith("Supplementary Table 1:")]
    check(len(tables) == 1, "Supplementary Table 1 missing or ambiguous")
    header = (
        "Supplementary Table 1: Demographic and clinical characteristics, telomeric cfDNA level, "
        "and telomere length of control women Sample ID Age Race BMI Current smoking status "
        "Menstrual status 10-year risk Telomeric cfDNA level (± S.E.*) Relative telomere length (± S.E.*)"
    )
    foot = "*S.E., standard error of the mean."
    t = tables[0]
    check(t.startswith(header) and t.endswith(foot), "Unexpected PDF table layout")
    parts = t[len(header) : -len(foot)].split()
    check(len(parts) == 28 * 13, "Unexpected PDF table size")
    controls = index(
        [
            parts[i : i + 6]
            + [
                None,
                parts[i + 6],
                " ".join(parts[i + 7 : i + 10]),
                " ".join(parts[i + 10 : i + 13]),
            ]
            for i in range(0, len(parts), 13)
        ]
    )
    check(not (carriers.keys() & controls.keys()), "Cross-group duplicate")

    def parse(r):
        key, age, race, bmi, smoking, status, gene, risk, plasma, tl = r
        check(
            re.fullmatch(r"[A-Za-z]+\d+-\d+", key)
            and race.isalpha()
            and re.fullmatch(r"\d+\.\d+%", risk),
            "Misaligned demographics",
        )
        check(
            smoking in ("No", "Yes") and status.lower() in ("pre", "post", "n/a"),
            "Covariate code",
        )
        check(
            gene in ("BRCA1", "BRCA2", "BRCA1 & BRCA2")
            if key in carriers
            else gene is None,
            "Unexpected mutation category",
        )
        # All participants are women. Controls lack a reported gene status.
        return {
            "age": number(age),
            "male": 0,
            "bmi": number(bmi),
            "smoke": int(smoking == "Yes"),
            "menopause": {"pre": 0, "post": 1, "n/a": None}[status.lower()],
            "gene": gene,
            "plasma": estimate(plasma),
            "tl": estimate(tl),
        }

    return [parse(r) for r in carriers.values()], [parse(r) for r in controls.values()]


def load(folder):
    dc, marrow = plasma_tables(folder)
    carriers, controls = women(folder)
    return {"dc": dc, "marrow": marrow, "carriers": carriers, "controls": controls}
