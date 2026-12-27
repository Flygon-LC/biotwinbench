"""Read only the fields needed for retrospective cohort checks from public tables."""

import hashlib
import urllib.request
from contextlib import closing
from pathlib import Path

import numpy as np

FILES = {
    "22424629.xlsx": (
        "https://ndownloader.figshare.com/files/39870904",
        "4369cc57fc96e74d0025f6e64af630a04e26684ad49fcfd7f80db75b50d9428e",
    ),
    "h6.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC7904810.1/41467_2021_21247_MOESM6_ESM.xlsx",
        "be690821703a6a93492e60fa76d966ae8587ff30313cceafcccb5dbe8cadb0db",
    ),
}


def row(r, europe):
    if europe:
        if (
            not str(r[30]).startswith("initial")
            or r[18] is not None
            or any(
                r[j] in (None, "NA", "n.e.")
                for j in (4, 5, 19, 20, 21, 23, 24, 25, 26, 28, 29)
            )
        ):
            return None
        atrx = r[6] != "-" or r[7] not in ("-", "intronic", "NA")
        return (
            r[21] == "≥ 18 months",
            r[19] == "M",
            r[20] == "4",
            r[29] == "HR",
            r[28] == "amp",
            atrx,
            not atrx and r[7] == "NA",
            r[5],
            r[4] == "pos",
            r[8] != "-",
            True,
            "primary tumor site" in r[30],
            r[26],
            r[24],
            r[25],
            r[23],
        )
    if r[30] is None or r[25] == "Unknown":
        return None
    return (
        r[17] >= 18 * 365.25 / 12,
        r[14] == "Male",
        r[24] == "Stage 4",
        r[30] == "High Risk",
        r[25] == "Amplified",
        r[5] not in ("Wild-type", "N/A"),
        r[5] == "N/A",
        r[6],
        r[7] == "Positive",
        r[9] == "TERT.SV",
        r[9] != "N/A",
        True,
        r[21],
        r[20] == "Dead",
        r[19],
        r[18] != "Censored",
    )


def load(folder, download=False):
    from openpyxl import load_workbook

    result = []
    for i, (name, (url, digest)) in enumerate(FILES.items()):
        path = Path(folder) / name
        verify(path, url, digest, download)
        with closing(load_workbook(path, read_only=True, data_only=True)) as book:
            sheet = book.worksheets[0]
            if sheet["A3" if i else "A1"].value != ("NBD ID" if i else "TARGET.USI"):
                raise ValueError("Unexpected schema")
            entries = []
            seen = set()
            for r in sheet.iter_rows(min_row=4 if i else 2, values_only=True):
                entry = row(r, i)
                if entry is None:
                    continue
                if not r[0] or r[0] in seen:
                    raise ValueError("Duplicate or missing study ID")
                seen.add(r[0])
                entries.append(entry)
        a = np.asarray(entries, float)
        if (
            len(a) != (117 if i else 133)
            or not np.isfinite(a).all()
            or np.any(a[:, 12] < a[:, 14])
        ):
            raise ValueError("Unexpected follow-up")
        result.append(a)
    return result


def verify(path, url, digest, download):
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=90) as stream:
            content = stream.read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Download mismatch")
        with path.open("xb") as stream:
            stream.write(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Input changed")
