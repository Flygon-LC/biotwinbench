"""Oshakbayev (2026), Mendeley Data 10.17632/pggxcpbs4n.1, CC BY 4.0.

Recompute the paired cycle differences from the reported technical readings.
Only aggregate checks leave the private cache workflow.
"""

import os
import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

URL = "https://data.mendeley.com/public-api/zip/pggxcpbs4n/download/1"
MEMBER = "2026.11.08_Lifespan_WL_Depersonalised.xlsx"
SHA256 = "6eb03bc79106b507b256c585ce57e94fe4516e6abaa4a675efd22f28b1ee2c8e"
SIZE = 89822
GROUP_SIZES = (37, 36, 34)


def _source(cache, download):
    folder = Path(cache).expanduser().resolve()
    if folder.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Keep the cache outside the checkout")
    if download:
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not folder.is_dir() or folder.stat().st_mode & 0o077:
        raise ValueError("Private cache directory required (mode 0700)")
    path = folder / "kz.xlsx"
    if path.is_symlink():
        raise ValueError("Cache symlink")
    if download and not path.exists():
        response = subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "2",
                "--max-filesize",
                "2000000",
                "--max-time",
                "60",
                URL,
            ],
            capture_output=True,
            check=True,
            timeout=200,
        )
        with ZipFile(BytesIO(response.stdout)) as archive:
            files = [f for f in archive.infolist() if Path(f.filename).name == MEMBER]
            if len(files) != 1 or files[0].file_size != SIZE:
                raise ValueError("Unexpected Mendeley archive")
            raw = archive.read(files[0])
        if sha256(raw).hexdigest() != SHA256:
            raise ValueError("Downloaded workbook changed")
        with NamedTemporaryFile(dir=folder) as tmp:
            tmp.write(raw)
            tmp.flush()
            os.link(tmp.name, path)
    if not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("Missing or invalid cached kz.xlsx")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Cached workbook changed")
    return raw


def _clusters(readings):
    """Use first row position as a local label for each six-reading profile."""
    flat = readings.reshape(len(readings), 6)
    # Missing reads are part of the signature and cannot equal a positive Ct.
    _, first, index, count = np.unique(
        np.nan_to_num(flat, nan=-1),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    return first[index.ravel()], count[index.ravel()] > 1


def load(cache, download=False):
    """Return aligned in-memory columns. T and U are baseline and six-month ΔCt."""
    book = load_workbook(
        BytesIO(_source(cache, download)), read_only=True, data_only=True
    )
    try:
        assay = [r for r in book["3-Gr+"].values if isinstance(r[21], (int, float))]
        clinical = np.asarray(list(book["n=107"].values)[1:], dtype=float)
    finally:
        book.close()

    # Pair within group by order. The clinical sheet lacks participant IDs.
    group = np.repeat([1, 2, 3], GROUP_SIZES)
    ordinal = np.concatenate([np.arange(1, n + 1) for n in GROUP_SIZES])
    if (
        clinical.shape != (len(group), 9)
        or not np.isfinite(clinical).all()
        or not np.array_equal(clinical[:, 0], group)
        or not np.array_equal([r[2] for r in assay], ordinal)
        or not np.isin(clinical[:, 4], [0, 1]).all()
    ):
        raise ValueError("Unexpected clinical or assay blocks")

    # D:O contains three readings each of telomeres and β-globin at two visits.
    ct = np.asarray(
        [[np.nan if v == "n/a" else v for v in r[3:15]] for r in assay], dtype=float
    ).reshape(len(group), 4, 3)
    if (
        not np.array_equal(np.isnan(ct).sum(axis=(0, 2)), [0, 0, 2, 0])
        or (np.isfinite(ct).sum(axis=2) < 2).any()
        or np.nanmin(ct) <= 0
    ):
        raise ValueError("Unexpected technical readings")
    means = np.nanmean(ct, axis=2)
    t, u = (means[:, 2:] - means[:, :2]).T
    # Check all four means, T, U and ΔΔCt in P:V plus clinical column H.
    if not np.allclose(
        np.column_stack((means, t, u, u - t, u - t)),
        np.column_stack(([r[15:22] for r in assay], clinical[:, 7])),
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("Assay means or cross-sheet order changed")
    base, repeat0 = _clusters(ct[:, ::2])
    cluster, repeat1 = _clusters(ct[:, 1::2])
    # The only repeated baseline pair also shares its follow-up readings.
    if not np.array_equal(cluster[base], cluster) or not np.array_equal(
        group[cluster], group
    ):
        raise ValueError("Unexpected overlap of assay profiles or groups")
    _, weight0, weight1, age, sex, duration, reported_kg, _, fold = clinical.T
    return {
        "group": group,
        "age": age,
        "sex": sex.astype(int),
        "duration": duration,
        "weight0": weight0,
        "weight1": weight1,
        "T": t,
        "U": u,
        "tel0": means[:, 0],
        "tel1": means[:, 1],
        "hbg0": means[:, 2],
        "hbg1": means[:, 3],
        "ambiguous": repeat0 | repeat1,
        "cluster": cluster,
        "repeat0": repeat0,
        "repeat1": repeat1,
        "partial": np.isnan(ct).any(axis=(1, 2)),
        "weight_mismatch": np.abs(weight0 - weight1 - reported_kg) > 1e-6,
        "fold_mismatch": np.abs(2 ** (u - t) - fold) > 1e-6,
    }


def qc(data):
    """Counts of rows, including both members of any repeated assay pair."""
    return {
        "rows": len(data["group"]),
        "group_sizes": np.bincount(data["group"])[1:].tolist(),
        **{
            key: int(data[key].sum())
            for key in (
                "ambiguous",
                "repeat0",
                "repeat1",
                "partial",
                "weight_mismatch",
                "fold_mismatch",
            )
        },
    }
