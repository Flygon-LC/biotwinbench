"""Load only public Fig. 2 summary measurements from Zhou et al."""

import io
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import openpyxl

HERE = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip"
DIGEST = "4c0fff39330c04708053a0f3717c18b5f08dbede48e7042443930d9c393ef75d"


def source(folder, download=False):
    path = Path(folder) / "trio-source.zip"
    if not path.exists() and download:
        with urlopen(URL, timeout=120) as response:
            data = response.read(18000000)
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError("Changed source download")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Changed source archive")
    with ZipFile(io.BytesIO(data)) as z:
        wb = openpyxl.load_workbook(
            io.BytesIO(z.read("fig2_source_data.xlsx")), read_only=True
        )
    try:
        header, *rows = wb["fig2abc"].values
    finally:
        wb.close()
    if (
        header[2:]
        != (
            "child_age",
            "child_mean_tl",
            "mother_age",
            "mother_mean_tl",
            "father_age",
            "father_mean_tl",
            "note",
        )
        or len(rows) != 75
        or len({r[0] for r in rows}) != 75
    ):
        raise ValueError("Unexpected family table")
    output = []
    flag = []
    for _, _, age, y, ma, m, fa, f, note in rows:
        if all(isinstance(a, int) for a in (age, ma, fa)):
            output.append((y, age, m, f, ma - age, fa - age))
            flag.append(note == "excluded for regression")
    if (len(output), sum(flag)) != (71, 3):
        raise ValueError("Changed age inventory")
    return np.array(output, float), np.array(flag)
