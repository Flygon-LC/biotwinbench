"""Pinned public supplements to Wu et al. and Flynn et al."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

PINS = {
    "flynn4": "7b34a9d88810d2dcf0babe02a94e0d2d2bd0b5dcdf5a0adc7c3bee7fe09f495c",
    "flynn12": "d4e0bd279671499945150844cc543976cace593ce418084175697a88306fd2e5",
    2: "872dab74ef2ee218f488aadcccaf7e88a080be06ccd2bb9d12f996e03dfa81db",
    3: "b1d73946918e99e29fb73d45efd62e76ad866441b01862d12144870074c09573",
    12: "8ca0a1f4016d6965c61eba990b7e38c40d0de72720d8391369b1e57ddf2c62d5",
}
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12727880.1/41467_2025_67190_MOESM{}_ESM.xlsx"


def workbook(cache, i, download):
    if isinstance(i, str):
        path = cache / f"{i}.xlsx"
        url = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11914184.1/41467_2025_57595_MOESM{}_ESM.xlsx".format(
            i.removeprefix("flynn")
        )
    else:
        path = cache / f"t{i}.xlsx"
        url = URL.format(i)
    if path.is_symlink():
        raise ValueError("Cache symlink")
    fetch = download and not path.exists()
    if fetch:
        with urlopen(url, timeout=90) as f:
            data = f.read(25000000)
    else:
        with path.open("rb") as f:
            data = f.read(25000000)
    if sha256(data).hexdigest() != PINS[i]:
        raise ValueError(f"Unexpected content for {path.name}")
    if fetch:
        with NamedTemporaryFile(dir=cache, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        tmp.replace(path)
    return load_workbook(BytesIO(data), read_only=True, data_only=True)


def check_cache(folder, download=False):
    cache = Path(folder).expanduser().resolve()
    if cache.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Use a cache outside the checkout")
    if download:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not cache.is_dir() or cache.stat().st_mode & 0o077:
        raise ValueError("Private cache required")
    return cache


def load(folder, download=False):
    cache = check_cache(folder, download)
    meta = {
        r[2]: r[21]
        for r in workbook(cache, 2, download)["Sheet1"].iter_rows(
            min_row=2, values_only=True
        )
        if r[2]
    }
    controls = {
        r[0]
        for r in workbook(cache, 12, download)["Figure1B-C"].iter_rows(
            min_row=4, max_row=15, values_only=True
        )
    }
    table = workbook(cache, 3, download)["Table S2"]
    head, *rows = table.values
    if [head[i] for i in (1, 4, 10, 11, 22)] != [
        "RRID",
        "Cancer_Category",
        "C-Circle_Category",
        "Telomerase_Activity_%MCF7",
        "Telomere_Content",
    ]:
        raise ValueError("Unexpected schema")
    if (
        len(rows) != 976
        or len(meta) != 976
        or set(meta) != {r[1] for r in rows}
        or len(controls) != 12
        or not controls <= {r[0] for r in rows}
    ):
        raise ValueError("Unmatched cell lines")
    groups = np.array([r[4] for r in rows])
    label = np.array([r[10] for r in rows])
    if set(label) != {"Positive", "Low Positive", "Negative"}:
        raise ValueError("Unexpected labels")
    x = np.array([(r[22], r[11]) for r in rows], float)
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Invalid predictors")
    flags = np.array(
        [(meta[r[1]] != 0, r[0] in controls, r[4] == "Non-Cancerous") for r in rows]
    )
    return (
        np.log2(1 + x),
        (label != "Negative").astype(float),
        groups,
        flags,
        label == "Low Positive",
    )


def extra(folder, download=False):
    cache = check_cache(folder, download)
    wu = workbook(cache, 12, download)["Figure4C-F,H"]
    mrna = {
        r[10]: r[11]
        for r in wu.iter_rows(min_row=8, values_only=True)
        if r[10] is not None
    }
    lines = list(workbook(cache, 3, download)["Table S2"].values)[1:]
    if len(mrna) != 951 or not set(mrna) <= {a[0] for a in lines}:
        raise ValueError("Mismatch in Wu Figure 4E")
    activity = np.array([a[13] for a in lines])
    expression = np.array([mrna.get(a[0], np.nan) for a in lines], float)
    return activity, expression


def tumors(folder, download=False):
    cache = check_cache(folder, download)
    source = workbook(cache, "flynn12", download)
    panel = list(workbook(cache, "flynn4", download)["Supplementary Data 2"].values)[2:]
    tab = list(source["Fig4c"].values)[1:]
    mrna = {r[0]: r[1] for r in tab}
    verify = {a[0]: (a[2], a[5]) for a in list(source["Fig5b"].values)[1:]}
    if (
        len(mrna) != len(tab)
        or len(verify) != len(panel)
        or len({r[0] for r in panel}) != 94
    ):
        raise ValueError("Duplicate or missing IDs")
    x = []
    y = []
    patients = []
    for r in sorted(panel, key=lambda a: a[0]):
        name, ratio, label, measured = r[0], r[16], r[25], r[33]
        check, call = verify[name]
        if (
            abs(ratio - check) > 1e-6
            or call != label.replace(" - Low", "")
            or (measured == "Y") != (label != "No data")
        ):
            raise ValueError("Inconsistent assay")
        if measured != "Y":
            continue
        if label not in ("Negative", "Positive", "Positive - Low"):
            raise ValueError("Unknown assay")
        patients.append(name.split("-")[0])
        x.append((ratio, mrna.get(name, np.nan)))
        y.append(float(label != "Negative"))
    return np.array(x, float), np.array(y), np.unique(patients, return_inverse=True)[1]
