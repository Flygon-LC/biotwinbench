"""Read two public supplementary tables. Retain no sample names in analysis outputs."""

import csv
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/barthel-lab/telomere-SV-analysis/bc79a9f2d7fd44750bbd362a3afc50b3a994a635/plots/"
DATA = {
    "fig2.csv": (
        "fig2/supplmentary_SV-rate-prop_Table.csv",
        "99178b3de46d5ce5f72f923b46c4cad489b2a46a8f6c504ae3d3954623458030",
    ),
    "fig4.csv": (
        "fig4/supplmentary_Telomere_Table.csv",
        "ae3e2d7a1829d6f5213d0f2b16da01fba9eccc9039054c82d974e591bf2837b4",
    ),
}
KINDS = ["DEL", "INS", "BND", "DUP", "INV"]


def table(folder, name, download):
    url, digest = DATA[name]
    path = folder / name
    if download and not path.exists():
        with urlopen(BASE + url, timeout=40) as r:
            data = r.read(500000)
        if sha256(data).hexdigest() != digest:
            raise ValueError("Source changed")
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with path.open("xb") as f:
            f.write(data)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Digest mismatch")
    with path.open() as f:
        return list(csv.DictReader(f))


def load(folder, download=False):
    variants, lengths = [table(folder, k, download) for k in DATA]
    ids = sorted({r["Sample"] for r in lengths})
    if len(ids) != 20 or set(ids) != {r["Sample"] for r in variants}:
        raise ValueError("Inconsistent samples")
    arms = [f"chr{i}{side}" for i in range(1, 23) for side in "pq"]
    sizes = np.full(44, np.nan)
    counts = np.zeros((20, 44, len(KINDS)))
    tl = np.full((20, 44), np.nan)
    for r in lengths:
        i, j = ids.index(r["Sample"]), arms.index(r["Chr_Arm"])
        if np.isfinite(tl[i, j]) or float(r["Mean_TL_bp"]) <= 0:
            raise ValueError("Invalid length")
        tl[i, j] = np.log(float(r["Mean_TL_bp"]))
    for r in variants:
        i, j, k = (
            ids.index(r["Sample"]),
            arms.index(r["Chr_Arm"]),
            KINDS.index(r["SV_Type"]),
        )
        value = int(r["SV_Count"])
        size = value / float(r["SV_Rate"])
        if (
            value <= 0
            or counts[i, j, k]
            or (np.isfinite(sizes[j]) and abs(sizes[j] - size) > 1e-8)
        ):
            raise ValueError("Inconsistent count or arm size")
        counts[i, j, k] = value
        sizes[j] = size
    if not np.isfinite(sizes).all():
        raise ValueError("Missing sizes")
    return (
        tl.reshape(20, 22, 2),
        sizes.round(6).reshape(22, 2),
        counts.reshape(20, 22, 2, -1),
    )
