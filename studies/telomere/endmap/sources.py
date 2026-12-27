"""Paired chromosome arm summaries. Discard sample keys after joining published tables."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from studies.telomere.inheritance.sources import FILES as FAMILY
from studies.telomere.inheritance.sources import sheet
from studies.telomere.tissues.sources import verify

HERE = Path(__file__).parent
FILES = {"trio-source.zip": FAMILY["trio-source.zip"]}
TABLES = []
for i, sha in enumerate(
    (
        "9aa1c343209d2e21973b6a21ba383cc5684c6619e7ffd40b7cedc9d86e374a67",
        "600e622eb17d73857688fc8e3ee43c77f4177e18261a1aafbc1d77f9660ba215",
    ),
    7,
):
    name = f"41467_2024_48917_MOESM{i}_ESM.xlsx"
    TABLES.append(name)
    FILES[name] = (
        f"https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/{name}",
        sha,
    )
ARMS = [f"chr{n}{s}" for n in range(1, 23) for s in "pq"]


def read_table(path, with_sd=False):
    import openpyxl

    book = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = iter(book.active.values)
        if next(rows)[:11] != (
            "Cell_line",
            "Donor_age",
            "Flow_cell",
            "Chromosome",
            "Arm",
            "Reads",
            "Mean",
            "SD",
            "Min",
            "Q25",
            "Median",
        ):
            raise ValueError("Unexpected header")
        donors = {}
        for row in rows:
            if all(x is None for x in row):
                continue
            key = str(row[0]), int(row[1])
            values = donors.setdefault(key, {})
            arm = row[3] + row[4].lower()
            if arm in values:
                raise ValueError("Duplicate chromosome arm")
            values[arm] = (row[5], row[6], row[10])
            if with_sd:
                values[arm] += (float(row[7]) if row[5] > 1 else np.nan,)
        if any(set(v) != set(ARMS) for v in donors.values()):
            raise ValueError("Missing chromosome arm")
        return donors
    finally:
        book.close()


def load(directory, download=False):
    folder = verify(directory, download, FILES)
    f, t = [read_table(folder / n) for n in TABLES]
    if len(f) != 8 or len(t) != 6 or not t.keys() <= f.keys():
        raise ValueError("Unexpected pair count")
    pair = np.asarray([[[tab[k][a] for a in ARMS] for k in t] for tab in (f, t)], float)
    with ZipFile(folder / "trio-source.zip") as z:
        rows = sheet(BytesIO(z.read("fig1_source_data.xlsx")), "fig1c")
    if rows[0] != ("chr_arm", "telomere_length") or len(rows) != 6726:
        raise ValueError("Wrong arm reference")
    ref = np.array([np.median([x for arm, x in rows[1:] if arm == a]) for a in ARMS])
    if not all(np.isfinite(x).all() and (x > 0).all() for x in (ref, pair)):
        raise ValueError("Invalid units")
    return pair, ref
