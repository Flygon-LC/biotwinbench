"""Use only early inputs, never baseline titers selected by a later response."""

from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_response import Studies, center, percentile

REGIONS = {
    **dict.fromkeys(["SDY1119", "SDY269", "SDY270", "SDY56"], "GA"),
    **dict.fromkeys(["SDY400", "SDY404", "SDY520", "SDY63", "SDY640"], "CT"),
}


EXTRA = {
    "SDY1260": "IgG",
    "SDY984": "IgG",
    "SDY1364": "IgG",
    "SDY67": "early",
    "SDY1276": "late",
}


def read(path, external=False):
    path = Path(path)
    rows = [line.split() for line in (path / "early").read_text().splitlines()]
    s = np.array([row[0] for row in rows])
    regions = EXTRA if external else REGIONS
    use = np.array(
        [sum(s == k) >= 12 and k not in (REGIONS if external else EXTRA) for k in s]
    )
    s = s[use]
    if set(s) != set(regions):
        raise ValueError("Unexpected eligible studies")
    r = np.array([regions[k] for k in s])
    d = Studies(s, r)
    a = np.array([row[1:5] for row in rows], float)[use]
    age, female, week, late = a.T
    if external:
        if not np.all(
            week == np.where(s == "SDY67", 3, np.where(s == "SDY1276", 14, 7))
        ):
            raise ValueError("Wrong day")
    elif not np.all((week >= 6) & (week <= 8)):
        raise ValueError("Invalid week")
    if not np.all((late >= 21) & (late <= 46)):
        raise ValueError("Invalid time")
    base = np.empty((len(s), 3))
    y = np.empty(len(s))
    study_info = {}
    for key, idx in zip(d.names, d.keys, strict=True):
        pre, post = [
            np.array([rows[j][k].split(",") for j in np.flatnonzero(use)[idx]], float)
            for k in (5, 6)
        ]
        if pre.shape != post.shape:
            raise ValueError("Antigen mismatch")
        p = np.column_stack([percentile(v) for v in pre.T])
        base[idx] = np.c_[p.mean(1), p.min(1), p.max(1)]
        y[idx] = np.column_stack([percentile(v) for v in post.T]).mean(1) - 0.5
        study_info[key] = {
            "n": len(idx),
            "region": regions[key],
            "antigens": pre.shape[1],
        }
    clinical = center(s, np.c_[age, age**2, female, base, base[:, 0] ** 2])
    genes = (path / "genes").read_text().splitlines()
    names = (path / "names").read_text().splitlines()
    loc = {g: i for i, g in enumerate(genes)}
    panels = [
        np.array([loc[g] for g in row.split()], int)
        for row in (path / "panels").read_text().splitlines()
    ]
    if len(panels) != len(names):
        raise ValueError("Panel mismatch")
    start, delta = [
        np.fromfile(path / k, dtype="<f8").reshape(len(rows), len(genes))[use]
        for k in ("start", "delta")
    ]
    return (
        d,
        r,
        age,
        base[:, 0] - 0.5,
        clinical,
        y,
        study_info,
        genes,
        names,
        panels,
        start,
        delta,
    )


def modules(d, x, panels, shared=False):
    scores = np.zeros((len(x), len(panels)))
    counts = []
    common = np.isfinite(x).all(0)
    for idx in d.keys:
        good = common if shared else np.isfinite(x[idx]).all(0)
        z = center(np.zeros(len(idx)), np.where(good, x[idx], 0.0), True)
        cols = [p[good[p]] for p in panels]
        counts.append([len(p) for p in cols])
        m = np.column_stack(
            [z[:, p].mean(1) if len(p) else np.zeros(len(idx)) for p in cols]
        )
        scores[idx] = center(np.zeros(len(idx)), m, True)
    return scores, np.array(counts)
