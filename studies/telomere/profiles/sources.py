"""Reuse both pinned source parsers. Store no participant rows in reports."""

from hashlib import sha256
from pathlib import Path

import numpy as np


def load(folder, download=False):
    from studies.telomere.graft.sources import load as graft
    from studies.telomere.hematology.sources import load as blood

    if (
        sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest()
        != "acd6ab76fe57c7daacb6642c80b5841f0ea9107dd44d2611a5a0d8a4c8e88f86"
    ):
        raise ValueError("plan changed")
    sheets = []
    for x, _ in blood(folder, download).values():
        a = x[:, [2, 3, 4, 6, 1]]
        sheets.append(a[(x[:, 0] >= 18) & np.isfinite(a).all(1)])
    (_, d, r, _, _), _, flags = graft(folder, download)
    if (
        list(map(len, sheets)) != [75, 281]
        or d.shape != (30, 5)
        or flags.any(1).sum() != 4
    ):
        raise ValueError("unexpected source coverage")
    return sheets, (r - d)[:, [1, 2, 3, 4, 0]], ~flags.any(1)
