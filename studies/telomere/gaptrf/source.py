"""Load only Figure2B in Wu et al. Source Data, keeping inputs outside the repo."""

from collections import Counter
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12727880.1/41467_2025_67190_MOESM12_ESM.xlsx"
DIGEST = "8ca0a1f4016d6965c61eba990b7e38c40d0de72720d8391369b1e57ddf2c62d5"


def workbook(folder, download):
    path = Path(folder).expanduser().resolve() / "source.xlsx"
    if path.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Use a cache outside the checkout")
    if path.is_file():
        data = path.read_bytes()
    elif download:
        with urlopen(URL, timeout=120) as response:
            data = response.read()
    else:
        raise FileNotFoundError("Missing source.xlsx. Supply --download to fetch it.")
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Source workbook checksum mismatch")
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return data


def parse(rows):
    if (
        len(rows) != 40
        or " ".join(str(rows[0][1]).split()) != "Telomere length change (bp/PD)"
        or tuple(rows[1]) != (None, "T1", "T2", "T3", "T4", "T5", "T5")
    ):
        raise ValueError("Unexpected Figure2B schema")
    ids = [str(row[0] or "").strip().casefold() for row in rows[2:]]
    if not all(ids) or len(set(ids)) != 38:
        raise ValueError("Expected 38 unique line labels")
    lengths = Counter()
    for row in rows[2:]:
        count = sum(v is not None for v in row[1:])
        if (
            len(row) != 7
            or any(v is not None for v in row[count + 1 :])
            or any(
                type(v) not in (int, float) or not np.isfinite(v)
                for v in row[1 : count + 1]
            )
        ):
            raise ValueError("Expected consecutive, finite measurement intervals")
        lengths[count] += 1
    if lengths != {2: 4, 3: 26, 4: 7, 6: 1}:
        raise ValueError("Unexpected interval counts")
    # The only missing values are four lines without T3.
    return np.asarray([r[1:4] for r in rows[2:]], float)


def load(folder, download=False):
    from openpyxl import load_workbook

    with closing(
        load_workbook(BytesIO(workbook(folder, download)), read_only=True)
    ) as book:
        return parse(list(book["Figure2B"].values))
