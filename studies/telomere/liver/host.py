"""Cross-organ transport diagnostic and checks on the two assay channels."""

import argparse
import json
import os
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyreadstat
from openpyxl import load_workbook

from biotwinbench.simulators.telomere_liver import (
    Holdout,
    NoComparisons,
    host_scores,
    source_slope,
)

from .evaluate import HERE, clean
from .sources import FILE, ROOT, load

PLAN = "c973c33a4a8bb30215328a326c3bfe39bdfd5702c736b39e8427c46c277e8d2b"
LUNG = "pone.0189467.s002.xlsx"
DIGEST = "fe051b960d7bb76094516fa6dc468f6ce66338ce4b08d2bf47f1a503f1aa060a"


def read(folder, download=False):
    a = load(folder, download)
    d, _ = pyreadstat.read_sas7bdat(
        folder / FILE,
        output_format="dict",
        usecols=[
            "T_Ct_Normal",
            "S_Ct_Normal",
            "Survtime",
            "D_Ct_qc",
            "D_Ct_Normalx",
            "Plate",
        ],
    )
    use = np.isfinite(np.asarray(d["Survtime"], float))

    def col(k):
        return np.asarray(d[k], float)[use]

    ct = np.c_[col("T_Ct_Normal"), col("S_Ct_Normal")] * np.log(2)
    if (
        not np.array_equal(a.batch, col("Plate"))
        or not np.allclose(a.nearby, np.log(col("D_Ct_Normalx")))
        or not np.allclose(ct[:, 1] - ct[:, 0] + np.log(2) * col("D_Ct_qc"), a.nearby)
    ):
        raise ValueError("Measurement check failed")
    p = folder / LUNG
    if download and not p.exists():
        with urlopen(ROOT + "PMC5744955.1/" + LUNG, timeout=60) as f:
            buf = f.read()
        if sha256(buf).hexdigest() != DIGEST:
            raise ValueError("Download mismatch")
        with p.open("xb") as f:
            f.write(buf)
    if sha256(p.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Source changed")
    with closing(load_workbook(p, read_only=True, data_only=True)) as wb:
        rows = np.array(
            [
                [r[8], r[7], r[1]]
                for r in wb["Raw data"].iter_rows(min_row=3, values_only=True)
                if r[0] == "spor" and all(r[j] is not None for j in [1, 7, 8])
            ],
            float,
        )
    if len(rows) != 34 or sum(rows[:, 1]) != 26:
        raise ValueError("Source selection")
    return a, ct, rows


def gains(s):
    return {
        k + " vs " + j: 100 * (1 - s[k]["error"] / s[j]["error"])
        for k, js in {
            "source": (
                "clinical",
                "nearby",
                "reference",
                "tumor",
                "telomere",
                "reverse",
                "on_tumor",
                "free",
            ),
            "nearby": ("clinical", "reference", "telomere", "free"),
            "alone": ("flat",),
        }.items()
        for j in js
        if j in s
    }


def run(folder, download):
    if sha256((HERE / "HOST.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data, ct, rows = read(folder, download)
    slope = source_slope(rows, np.ones(len(rows)))
    use = data.time > 6
    a = data.select(use)
    c = ct[use]
    h = Holdout(a)
    main = host_scores(h, c, slope)
    score = gains(main)
    rng = np.random.default_rng(4881)
    n = len(h.groups)
    draws = []
    for _ in range(2000):
        copies = rng.multinomial(n, np.full(n, 1 / n))
        freq = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        try:
            b = source_slope(rows, freq)
            draws.append({"slope": b, **gains(host_scores(h, c, b, copies))})
        except NoComparisons:
            continue
    if len(draws) < 1900:
        raise ValueError("Too few refits")
    bounds = {
        k: np.quantile([r[k] for r in draws], [0.025, 0.975]).tolist() for k in draws[0]
    }
    rand = np.random.default_rng(486)
    null = [
        gains(host_scores(Holdout(a.permute(rand)), c, slope, quick=True))
        for _ in range(999)
    ]
    key = "source vs clinical"
    tail = {
        k: (1 + sum(q[k] >= score[k] - 1e-10 for q in null)) / 1000
        for k in (key, "nearby vs clinical")
    }
    alt = {"all": gains(host_scores(Holdout(a, across=True), c, slope))}
    for t in (0, 3, 12):
        mask = data.time > t
        alt["entry " + str(t)] = gains(
            host_scores(Holdout(data.select(mask)), ct[mask], slope)
        )
    for t in (36, np.inf):
        alt["end " + str(t)] = gains(host_scores(Holdout(a, end=t), c, slope))
    for p in (0.01, 1):
        alt["penalty " + str(p)] = gains(host_scores(h, c, slope, penalty=p))
    dropped = [
        gains(host_scores(h, c, slope, (h.groups != g).astype(int))) for g in h.groups
    ]
    omissions = {
        k: [min(d[k] for d in dropped), max(d[k] for d in dropped)] for k in score
    }
    transfer = (
        score[key] > 5
        and all(
            bounds["source vs " + k][0] > 0
            for k in ("clinical", "tumor", "nearby", "reference")
        )
        and min(v[key] for v in alt.values()) > 0
        and omissions[key][0] > 0
        and main["source"]["ordering"] > main["clinical"]["ordering"]
        and tail[key] < 0.025
    )
    local = all(
        bounds["nearby vs " + k][0] > 0 for k in ("clinical", "reference", "telomere")
    )
    return clean(
        {
            "plan": PLAN,
            "slope": slope,
            "scores": main,
            "gain": score,
            "valid": len(draws),
            "bounds": bounds,
            "tail": tail,
            "alt": alt,
            "omissions": omissions,
            "transfer": bool(transfer),
            "local": bool(local),
        }
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    out = HERE / "host.json"
    payload = (
        json.dumps(run(args.folder, args.download), allow_nan=False, indent=2) + "\n"
    )
    if args.check:
        if out.read_text() != payload:
            raise ValueError("Host scores changed")
        print("Cross-organ checks and refits reproduced.")
    else:
        out.write_text(payload)
