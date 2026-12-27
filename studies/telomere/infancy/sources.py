"""Pin public sources. Read only the outcome and declared baseline columns."""

from xml.etree import ElementTree as ET

import numpy as np

from studies.telomere.longitudinal import wash
from studies.telomere.tissues.sources import verify

DATA = "Schneper_et_al_telomere_length_preterm_infants.xlsx"
EARLY = "PMC7817026.xml"
LATE = "PMC3355073.xml"
ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    DATA: (
        "https://g-ef94ef.f0ad1.36fe.data.globus.org/10.34770/s1z7-fh55/414/" + DATA,
        "f13efdbcaf42967a2c6189bcbb78f52f28c092751d6670baf86a4f2c63798b13",
    ),
    EARLY: (
        ROOT + "PMC7817026.1/PMC7817026.1.xml",
        "ba2eeb315538ceb64216a4d4afd5b83ddc26ffe503ed589e83914b1e52f7cacf",
    ),
    LATE: (
        ROOT + "PMC3355073.1/PMC3355073.1.xml",
        "84d408fe4b82432760fa88b38388f5853326512634b056823e8cc40ad2caf554",
    ),
}


def published(folder):
    text = " ".join(ET.parse(folder / EARLY).getroot().itertext())
    if "1.26 (0.2), and near discharge (Time 3) was 1.02 (0.3)" not in text:
        raise ValueError("Changed early source")
    table = next(ET.parse(folder / LATE).iter("table-wrap"))
    rows = [["".join(el.itertext()).strip() for el in row] for row in table.iter("tr")]
    if rows[4][1:4] != ["birth", "11.2", "10.3"] or rows[5][1:4] != [
        "1",
        "10.0",
        "9.9",
    ]:
        raise ValueError("Changed age source")
    return np.log([1.02 / 1.26, 10.0 / 11.2, 9.9 / 10.3])


def cohort(path):
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        it = iter(wb["DATA"].values)
        keys = [0, 1, 2, 3, 4, 8, 12, 13, 14]
        header = next(it)
        if [header[i] for i in keys] != [
            "ID",
            "Group",
            "Sex",
            "Gestational_Age",
            "Birthweight",
            "Mother_Age_at_Birth",
            "TL_at_birth",
            "TL_at_termadjusted_age",
            "TL_at_one_year",
        ]:
            raise ValueError("Changed columns")
        rows = [[r[i] for i in keys] for r in it]
    finally:
        wb.close()
    if len(rows) != 74 or len({r[0] for r in rows}) != 74:
        raise ValueError("Study inventory changed")
    out = {}
    for group in ["preterm", "term"]:
        panel = [r for r in rows if r[1] == group]
        z = np.array([[{"M": 1, "F": 0}[r[2]], *r[3:6]] for r in panel], float)
        lengths = np.array(
            [[v if v != "NA" else np.nan for v in r[6:]] for r in panel], float
        )
        if np.any(lengths <= 0) or not np.isfinite(z).all():
            raise ValueError("Invalid values")
        out[group] = (z, np.log(lengths))
    return out


def load(folder, download=False):
    folder = verify(folder, download, FILES)
    dev = wash.load(folder, download)
    x = dev.baseline[:, 7]
    y = x + dev.change[:, 0]
    if len(y) != 535:
        raise ValueError("Unexpected development count")
    return cohort(folder / DATA), published(folder), np.column_stack((x, y)), dev.blocks


def pilot(folder, *, all_visits=False):
    """Rounded blood ratios. The main sensitivity check uses visits 1 and 3."""
    from pathlib import Path

    table = list(ET.parse(Path(folder).expanduser() / EARLY).iter("table-wrap"))[1]
    rows = []
    for row in table.iter("tr"):
        cells = list(row.iter("td"))
        if len(cells) == 4 and (cells[0].text or "").isdigit():
            rows.append(
                [float(cells[i].text) for i in ([1, 2, 3] if all_visits else [1, 3])]
            )
    if len(rows) != 10:
        raise ValueError("Incomplete printed pilot")
    return np.array(rows)
