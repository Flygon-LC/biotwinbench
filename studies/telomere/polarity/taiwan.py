"""Apply frozen European fits to a distinct Taiwanese cohort."""

import gzip
import math

import numpy as np

from biotwinbench.simulators.telomere_polarity import (
    block_score,
    forecast,
    panel,
    summarize,
)

from .replay import clean
from .sources import ROOT, checked, panels, verified

PLAN = "446a3b64c7b1dad70dabac9528c0ffc2f6996aa8a56ba6fe4b1053f6776e355e"
FILE = "GCST90726610.h.tsv.gz"
URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90726001-GCST90727000/GCST90726610/harmonised/"
    + FILE
)


def extract(folder, download):
    checked(ROOT / "TAIWAN.md", PLAN)
    path = verified(
        folder / FILE, download, URL, "6eefccad8ee82d8d4d1dd31a7270ce47", 81736425
    )
    want = {
        (
            str(r[1]).encode(),
            str(r[2]).encode(),
            frozenset([r[4].encode(), r[5].encode()]),
        ): r
        for p in panels()
        for r in p
    }
    out = {}
    with gzip.open(path) as fh:
        if (
            fh.readline().split()[:6]
            != b"chromosome base_pair_location effect_allele other_allele beta standard_error".split()
        ):
            raise ValueError("Taiwan header")
        for line in fh:
            ch, pos, ea, oa, b, s, _ = line.split(b"\t", 6)
            if ea + oa in (b"AT", b"TA", b"CG", b"GC") or len(ea) != 1 or len(oa) != 1:
                continue
            r = want.get((ch, pos, frozenset([ea, oa])))
            if r is None:
                continue
            if r[3] in out:
                raise ValueError("Repeated match")
            try:
                beta, se = float(b), float(s)
            except ValueError:
                continue
            if not (math.isfinite(beta) and math.isfinite(se) and se > 0):
                continue
            allele = r[5] if r[8] <= 0.5 else r[4]
            out[r[3]] = [beta if ea.decode() == allele else -beta, se]
    return out


def compare(c, y, se, pred):
    n = len(np.unique(c))
    if n < 2:
        raise ValueError("Insufficient chromosomes")
    draws = np.random.default_rng(241226).integers(n, size=(10000, n))
    loss = {name: block_score((f - y) / se, c, draws) for name, f in pred.items()}
    out = {
        "n": len(y),
        "chromosomes": n,
        "mse": {name: v[0] / len(y) for name, v in loss.items()},
    }
    passed = n >= 15 and len(y) >= 60
    for name in ("lung", "zero", "copy"):
        k = summarize(100 * (1 - loss["combined"] / loss[name]), n)
        passed = (
            passed and k["gain"] >= 5 and min(k["range"][0], k["minimum_delete"]) > 0
        )
        out[name] = k
    out["pass"] = bool(passed)
    return out


def run(data, external):
    checked(ROOT / "TAIWAN.md", PLAN)
    train = panel(data["initial"]["data"])
    out = {}
    for name, group in data.items():
        rows = group["data"]
        m = panel(rows)
        pred = forecast(train, "adeno", None if name == "initial" else m)
        pred["copy"] = m[:, 5]
        where = [i for i, r in enumerate(rows) if r[0] in external and r[6] == 0]
        y, se = np.asarray([external[rows[i][0]] for i in where]).T
        if not np.isfinite(y).all() or not np.isfinite(se).all() or np.any(se <= 0):
            raise ValueError("Invalid target")
        out[name] = compare(m[where, 0], y, se, {k: v[where] for k, v in pred.items()})
    return clean(out)
