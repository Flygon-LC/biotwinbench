"""Read only required columns from public research supplements."""

import numpy as np

from studies.telomere.tissues.sources import verify

P = "41467_2019_13824_MOESM3_ESM.xlsx"
U = "41588_2022_1211_MOESM18_ESM.xlsx"
B = "41588_2022_1211_MOESM4_ESM.xlsx"
ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    P: (
        ROOT + "PMC7002710.1/" + P,
        "2f8df7587bda93f12caa1a1020bdeb52240e80e7a88b855d764dad2fd3b99f68",
    ),
    U: (
        ROOT + "PMC9649442.1/" + U,
        "cdadb356ff8295ac43636f0fdddb8ddf94173f7d91edae95dcc4b8708edae452",
    ),
    B: (
        ROOT + "PMC9649442.1/" + B,
        "4a967e17e5e92aa220d77f12cabe85e1519bc783586ef9d19a66ee4c33f3d022",
    ),
}


def load(folder, download=False, with_sanger=False):
    import openpyxl

    path = verify(folder, download, FILES)

    def read(name, sheets):
        wb = openpyxl.load_workbook(path / name, read_only=True, data_only=True)
        try:
            return [
                list(
                    wb[s].iter_rows(
                        min_row=3 if name == B else 2,
                        max_row=487 if name == B else None,
                        values_only=True,
                    )
                )
                for s in sheets
            ]
        finally:
            wb.close()

    pan = [
        row
        for row in read(P, ["Supplementary_Table_1.txt"])[0]
        if row[1] == "Lymph-CLL"
    ]
    uk = read(U, ["EDfig8a"])[0]
    aux = read(B, ["Table S2", "Table S3", "Table S26"])
    for vals, n in [(pan, 90), (uk, 485)] + [(v, 485) for v in aux]:
        if len(vals) != n or len({v[0] for v in vals}) != n:
            raise ValueError("Pair count or key")
    tech, mut, kind = [{r[0]: r for r in table} for table in aux]

    def features(key):
        a, b, k = tech[key], mut[key], kind[key][1]
        if k not in ("Mutated", "Unmutated"):
            raise ValueError("Group")
        return [
            float(k == "Mutated"),
            *[a[i] for i in [9, 6, 7, 22, 19, 20]],
            *[np.log1p(b[i]) for i in [1, 2, 3]],
            np.log1p(b[15]) if b[15] != "NA" else 0,
            float(b[15] == "NA"),
        ]

    x = np.array([features(r[0]) for r in uk], float)
    if not np.isfinite(x).all() or x[:, -1].sum() != 25:
        raise ValueError("Invalid controls")

    def panel(table, cols):
        v = np.array(
            [[row[i] if row[i] != "NA" else np.nan for i in cols] for row in table],
            float,
        )
        if np.any(v <= 0):
            raise ValueError("Invalid input")
        return np.log(v)

    data = panel(pan, [10, 9]), panel(uk, [5, 4, 3, 1]), x
    if with_sanger:
        mask = np.array([kind[r[0]][3] is not None for r in uk])
        if mask.sum() != 264:
            raise ValueError("Sanger count")
        return (*data, mask)
    return data


ARTICLE = "PMC12995530.xml"
DOC = "12885_2022_9221_MOESM1_ESM.docx"
PUBLICATIONS = {
    ARTICLE: (
        ROOT + "PMC12995530.1/PMC12995530.1.xml",
        "323e7e9d123ca00861ba851b1a5cac05c727ff7d949e46184d83eb4f07e36c75",
    ),
    DOC: (
        ROOT + "PMC8812042.1/" + DOC,
        "520ba536dc522a8ddf2036cdd9bbd64eb90a7c2ccbfbfc081c0f455e39b22d26",
    ),
}


def contrasts(folder, download=False):
    import re
    from xml.etree import ElementTree as ET
    from zipfile import ZipFile

    path = verify(folder, download, PUBLICATIONS)
    text = "".join(ET.parse(path / ARTICLE).getroot().itertext())
    pair = re.findall(r"mutated.IGHV \(([0-9.]+) Kb vs. ([0-9.]+) Kb;", text)
    with ZipFile(path / DOC) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    table = list(root.iter(ns + "tbl"))[1]
    rows = [" ".join(x.itertext()) for x in table.findall(ns + "tr")]
    if (
        pair != [("2.66", "3.31")]
        or "IGHV" not in rows[1]
        or "mutated 79" not in rows[2]
        or "unmutated 119" not in rows[3]
    ):
        raise ValueError("Source changed")
    medians = [float(r.split("%) ")[1].split()[0]) for r in rows[2:4]]
    if medians != [0.94, 0.81]:
        raise ValueError("Median mismatch")
    return {
        "European": np.log(float(pair[0][1]) / float(pair[0][0])),
        "Czech": np.log(medians[0] / medians[1]),
    }
