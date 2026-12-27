"""Build baseline-only predictors from two public supplements. No row output."""

import warnings
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators.telomere_clocklink import Panel

FILES = {
    "mothers.xlsx": (
        "https://ndownloader.figshare.com/files/57487375",
        "be0be89c89dba7f8f98354131558cbce449f1fc2a44e155b0ca4694a755c4100",
    ),
    "sweden.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC7012595.1/elife-51507-supp2.xlsx",
        "eb2ce18467693d27338f215c3b81609e62a0f222e87c6f11b679320aa3db6269",
    ),
}


def verify(folder, download=False):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Cache must be outside the checkout")
    if download:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("Use a private, mode 0700 cache directory")
    for name, (url, expected) in FILES.items():
        path = root / name
        if path.is_symlink():
            raise ValueError("Cache entry is a symlink")
        if not path.exists() and download:
            with urlopen(url, timeout=90) as response:
                content = response.read(4000000)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Download changed for {name}")
            with NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cache checksum mismatch for {name}")
    return root


def read(path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book.active
        sheet.reset_dimensions()
        n = 44 if path.name == "mothers.xlsx" else 15
        return list(sheet.iter_rows(max_col=n, values_only=True))
    finally:
        book.close()


def observed(t, p, g):
    return (
        all(isinstance(v, (int, float)) and np.isfinite(v) for v in (t, p, g)) and t > 0
    )


def markers(age, t, p, g):
    return [-np.log(t), p - age, g - age]


def panel(rows):
    family, base, x, y, extra = zip(*rows, strict=True)
    return Panel(
        np.unique(family, return_inverse=True)[1],
        *(np.asarray(v, dtype=float) for v in (base, x, y, extra)),
    )


def mothers(data, last=False):
    columns = data[0]
    indices = [
        tuple(columns.index(k + "_" + wave) for k in ("aTL", "PhenoAge", "GrimAge2"))
        for wave in ("T0", "T6", "T36")
    ]
    rows = []
    for i, r in enumerate(data[1:]):
        v = [tuple(r[k] for k in triplet) for triplet in indices]
        visits = [k for k, x in enumerate(v) if observed(*x)]
        if len(visits) < 2:
            continue
        a, b = visits[0], visits[-1 if last else 1]
        age = r[1 if a == 0 else 7]
        if age is None:
            raise ValueError("missing baseline age")
        shift = (0, 2)[a]
        extra = [r[0], r[4], r[6 + shift], *(r[k + shift] for k in range(17, 41, 3))]
        rows.append(
            (
                i,
                [age, 1, int(a == 1), int(b == 2)],
                markers(age, *v[a]),
                markers(age, *v[b]),
                extra,
            )
        )
    return panel(rows)


def sweden(data, last=False, women=False):
    by_person = defaultdict(list)
    for r in data[1:]:
        if observed(r[6], r[9], r[10]) and (not women or r[4] == "women"):
            by_person[r[1]].append(r)
    rows = []
    for series in by_person.values():
        if len(series) < 2:
            continue
        series.sort(key=lambda r: r[5])
        a, b = series[0], series[-1 if last else 1]
        if b[5] <= a[5] or a[2] != b[2] or a[2] is None:
            raise ValueError("visit order or family")
        age = a[5]
        rows.append(
            (
                a[2],
                [age, a[4] == "women", a[3], b[5] - age],
                markers(age, a[6], a[9], a[10]),
                markers(age, b[6], b[9], b[10]),
                a[11:15],
            )
        )
    return panel(rows)
