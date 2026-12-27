"""Identification intervals from unlinked lists. Never reconstruct families."""

import io
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import openpyxl

from .sources import DIGEST, HERE, source

RECORD = "3559a7f18c32b713f5ebd1a424c51fd3779efa24d94376234480cd9d0555b327"


def interval(terms, n):
    """Mean of a signed sum on an unknown common subset of at least n children."""
    if not 1 <= n <= min(map(len, terms)):
        raise ValueError("Empty or infeasible overlap")
    ordered = [np.sort(s) for s in terms]
    return {
        "overlap": int(n),
        "counts": [len(t) for t in terms],
        "lower": sum(a[:n].mean() for a in ordered),
        "upper": sum(a[-n:].mean() for a in ordered),
        "marginal": sum(a.mean() for a in ordered),
    }


def groups(folder):
    rows, _ = source(folder)
    data = (folder / "trio-source.zip").read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Changed input")
    with ZipFile(io.BytesIO(data)) as z:
        wb = openpyxl.load_workbook(
            io.BytesIO(z.read("fig4_source_data.xlsx")), read_only=True
        )
    try:
        parts = {k: list(wb["fig4" + k].values)[1:] for k in "cde"}
    finally:
        wb.close()

    def contrast(cells):
        return [
            sign * np.array([v for k, v in cells if k == role], float)
            for role, sign in [("father", 1), ("mother", -1)]
        ]

    arms = {"all": contrast(parts["c"])}
    for name in ("Short", "Medium", "Long"):
        arms[name] = contrast([(k, v) for k, g, v in parts["e"] if g == name])
    ages = []
    for tag in ("<28", "28-33", ">33"):
        ages.append(
            contrast(
                [(k, v) for k, g, v in parts["d"] if g == "Age at conception " + tag]
            )
        )
    if [list(map(len, s)) for s in list(arms.values()) + ages] != [
        [70, 68],
        [67, 66],
        [66, 65],
        [64, 68],
        [18, 25],
        [27, 21],
        [21, 19],
    ]:
        raise ValueError("Unexpected child counts")
    tab = np.zeros((3, 3), int)
    ma, fa = np.digitize(rows[:, 4:].T, [28, 34])
    np.add.at(tab, (fa, ma), 1)
    return arms, ages, tab


def age_gap(lo, hi):
    return {
        "lower": hi["lower"] - lo["upper"],
        "upper": hi["upper"] - lo["lower"],
        "marginal": hi["marginal"] - lo["marginal"],
    }


def run(folder, results):
    if sha256((HERE / "PAIRING.md").read_bytes()).hexdigest() != RECORD:
        raise ValueError("Changed analysis note")
    arms, ages, tab = groups(folder)
    for name in ["Long", "Medium"]:
        arms["vs" + name] = arms["Short"] + [-v for v in arms[name]]
    panels = {k: interval(v, 75 - sum(75 - len(t) for t in v)) for k, v in arms.items()}
    age = {}
    for i, terms in enumerate(ages):
        f, m = map(len, terms)
        nf = tab[i].sum() - f
        nm = tab[:, i].sum() - m
        d = tab[i, i]
        if min(nf, nm) < 0:
            raise ValueError("Inconsistent age counts")
        age[i] = {"worst": interval(terms, d - nf - nm), "complete": interval(terms, d)}
    gap = {s: age_gap(age[0][s], age[2][s]) for s in ["complete", "worst"]}
    p = results["main"]["precision"]
    signal = (p["gap_rms"] * 28.5) ** 2
    return {
        "note": RECORD,
        "arms": panels,
        "age_table": tab.tolist(),
        "age_bins": list(age.values()),
        "older_minus_younger": gap,
        "design": {
            "signal_sd": signal**0.5,
            "ideal_pct": 100 * signal / (p["residual_sd"] ** 2 + signal),
        },
    }
