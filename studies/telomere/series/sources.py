"""Digest-checked public historical sources. Keep rows in memory and outside the archive."""

import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
SWEDEN = "elife-51507-supp2.xlsx"
US = "3041470.xml"
HOST = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    SWEDEN: (
        "PMC7012595.1/" + SWEDEN,
        "eb2ce18467693d27338f215c3b81609e62a0f222e87c6f11b679320aa3db6269",
    ),
    US: (
        "PMC3041470.1/PMC3041470.1.xml",
        "30cbb5b22377ce603dbb8cf93d3918f2463d74cb5d0c7ffe8d86adfccacf4ef1",
    ),
}
NAMES = [
    "telomere",
    "dnamage_horvath",
    "dnamage_hannum",
    "dnamage_pheno",
    "dnamage_grim",
    "physio_age",
    "cognition",
    "fai",
    "fi",
]


def read(folder, download=False):
    folder = Path(folder).resolve()
    if folder.is_relative_to(HERE.parents[2]):
        raise ValueError("Choose a private cache outside this project")
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    for name, (suffix, digest) in FILES.items():
        path = folder / name
        if path.is_symlink():
            raise ValueError("No links in cache")
        if download and not path.exists():
            for retry in range(3):
                try:
                    with urlopen(HOST + suffix, timeout=40) as f:
                        raw = f.read(1000000)
                    break
                except OSError:
                    if retry == 2:
                        raise
                    time.sleep(2)
            if sha256(raw).hexdigest() != digest:
                raise ValueError("Different download")
            with path.open("xb") as stream:
                stream.write(raw)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Source changed")
    article = " ".join(ElementTree.parse(folder / US).getroot().itertext())
    if not all(
        x in article
        for x in (
            "271 participants",
            "adjusted for baseline age, was −0.390",
            "5.8 years",
            "6.6 years",
        )
    ):
        raise ValueError("US benchmark not found")
    book = load_workbook(folder / SWEDEN, read_only=True, data_only=True)
    rows = defaultdict(list)
    try:
        book.active.reset_dimensions()
        it = book.active.iter_rows(max_col=15, values_only=True)
        if list(next(it))[1:] != [
            "id",
            "twin_pair_id",
            "measurement",
            "sex",
            "age",
            *NAMES,
        ]:
            raise ValueError("Unexpected header")
        for _, person, family, wave, sex, age, *values in it:
            rows[person].append(
                [family, age, wave, {"women": 1, "men": 0}[sex], *values]
            )
    finally:
        book.close()
    data = [np.array(sorted(v, key=lambda r: r[1]), float) for v in rows.values()]
    if (len(data), len({a[0, 0] for a in data}), sum(map(len, data))) != (
        845,
        445,
        3973,
    ):
        raise ValueError("Wrong sample")
    for a in data:
        if (
            not np.isfinite(a[:, :4]).all()
            or np.any(np.isinf(a))
            or np.any(a[:, 4] <= 0)
            or np.any(np.diff(a[:, 1:3], axis=0) <= 0)
            or np.any(np.ptp(a[:, [0, 3]], axis=0) > 0)
        ):
            raise ValueError("Visit order or values changed")
    return data
