"""Historical cell-series tests. Early forecasts and target-calibrated imputations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_age_map import fractional, nested, time_forecasts
from studies.telomere.endmap.origin import DOC, TABLE, optical
from studies.telomere.endmap.tail import ARMS as ALL
from studies.telomere.endmap.tail import FILES, series
from studies.telomere.inheritance.evaluate import clean

from .evaluate import weights
from .sources import ARMS, HERE, sources, verify
from .stress import comparison

PLAN = "f0817e22d4e910276cb424f0aa11f469af5de5661da1faf24764c329f063be69"
FILE = "41467_2024_48917_MOESM5_ESM.xlsx"


def prospect(h, x, chrom):
    obs = h[3] - h[4:]
    forecasts = time_forecasts(
        h[:4], [66.2, 68.7, 71.4, 85], [96, 106.1], {**x, "local": h[3]}
    )
    w = weights(chrom)

    def pool(pred):
        return np.sqrt(((pred - obs) ** 2).mean(0))

    out = {}
    for key, p in forecasts.items():
        base = forecasts["uniform"]
        v = comparison(0, pool(p), pool(base), w)
        v["horizons"] = [
            comparison(a, b, m, w)["gain"] for a, b, m in zip(obs, p, base, strict=True)
        ]
        out[key] = v
    return out


def impute(d, mask, first, count, y):
    c = d["chrom"][mask]
    child = d["child"][mask]
    slope = -d["age"][mask, 5]
    w = weights(c)
    y = y[mask]
    base = fractional(np.ones(len(c)), y, c)
    out = {"ends": len(y), "chromosomes": len(set(c))}
    for k, x in [("child", child), ("age", slope), ("first", first[mask])]:
        out[k] = comparison(y, fractional(x, y, c), base, w)
    z = np.c_[d["anatomy"][mask], first[mask], count[mask]]
    for name, q in [("linear", False), ("quadratic", True)]:
        out[name] = comparison(
            y, nested(np.c_[z, child, slope], y, c, q), nested(z, y, c, q), w
        )
    return out


def study(folder, download):
    if sha256((HERE / "TIME.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed time check")
    d = sources(folder, download)
    verify(folder, download, {FILE: FILES[FILE], **DOC})
    idx = [ALL.index(a) for a in ARMS]
    data = series(folder / FILE, "Cell_line")[:, idx, :]
    if not np.all(data[:, :, :3] > 0):
        raise ValueError("Missing end summary")
    observed, n = (a[:, idx] for a in optical(folder / TABLE))
    mask = n.min(0) > 0
    profile = {"child": d["child"], "age": -d["age"][:, 5]}
    h = data[:, :, 1]
    return {
        "plan": PLAN,
        "mean": prospect(h, profile, d["chrom"]),
        "median": prospect(data[:, :, 2], profile, d["chrom"]),
        "sequence": impute(d, d["chrom"] > 0, h[0], data[0, :, 0], h[3] - h[5]),
        "shared": impute(d, mask, h[0], data[0, :, 0], h[3] - h[5]),
        "optical": impute(d, mask, observed[0], n[0], observed[1] - observed[2]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(
            clean(study(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "timecourse.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Time series check changed")
        print("Time series results match.")
    else:
        path.write_text(text)
