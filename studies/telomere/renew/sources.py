"""Reconcile two independent readers of the public aggregate specimen tables."""

from pathlib import Path

import numpy as np

from studies.telomere.clone import joins
from studies.telomere.rearrangement import sources as old

HERE = Path(__file__).resolve().parent


def read(folder, download=False):
    folder = Path(folder).resolve()
    if folder.is_relative_to(HERE.parents[2]):
        raise ValueError("Keep the source cache outside this checkout")
    paths = old.fetch(folder, download)
    u, s = old.uk(paths), old.spain(paths)
    counts = old.sheet(paths["clinical"], "Table S3", 3, 487)
    changes = np.array(
        [[counts[k][2], counts[k][3]] for k in sorted(counts) if counts[k][15] != "NA"],
        float,
    )
    uk = {
        "x": np.column_stack(
            (np.log1p(u[:, :2]), u[:, 9:], np.log1p(changes), u[:, 8])
        ),
        "y": np.log(u[:, 3]),
        "normal": np.log(u[:, 4]),
        "z": u[:, 2],
    }
    flags = old.sheet(paths["clinical"], "Table S26", 3, 487)
    uk["sanger"] = np.array(
        [flags[k][3] is not None for k in sorted(counts) if counts[k][15] != "NA"]
    )
    v = joins.uk(paths, uk)
    uk["group"] = np.where(np.isfinite(v), 1 + (v >= 98).astype(int), 0)
    es = {
        "x": np.column_stack((np.log1p(s[:, :2]), s[:, 7:])),
        "y": np.log(s[:, 3]),
        "normal": np.log(s[:, 4]),
        "z": s[:, 2],
    }
    de, drops = joins.pcawg(paths, es)
    data = {"uk": uk, "spain": es, "germany": de}
    for d in data.values():
        d.setdefault("group", np.zeros(len(d["y"]), int))
        d["x"] = np.column_stack((d["x"][:, :2], d["normal"], d["x"][:, 2:]))
        if not np.isfinite(
            np.column_stack((d["x"], d["y"], d["z"]))
        ).all() or not np.all((d["z"] >= 0) & (d["z"] <= 1)):
            raise ValueError("Invalid observations")
    return data, drops
