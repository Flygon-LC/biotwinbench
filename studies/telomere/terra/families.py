"""Hold whole families of related projects out and rerun after family omissions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from biotwinbench.simulators.telomere_junctions import project

from .evaluate import delta, take, tidy
from .sources import load

HERE = Path(__file__).parent
FAMILIES = {
    "bone": "BOCA",
    "breast": "BRCA",
    "lymphoid": "CLLE",
    "bowel": "COAD",
    "prostate": "EOPC PRAD",
    "esophagus": "ESAD",
    "stomach": "GACA STAD",
    "brain": "GBM PBCA",
    "head and neck": "HNSC",
    "kidney": "KICH KIRC KIRP RECA",
    "liver": "LIHC LINC LIRI",
    "lung": "LUAD LUSC",
    "ovary": "OV",
    "pancreas": "PACA PAEN",
    "soft tissue": "SARC",
    "thyroid": "THCA",
    "uterus": "UCEC",
}


def labels(d):
    groups = {code: g for g, v in FAMILIES.items() for code in v.split()}
    return np.array([groups[k.split("-")[0]] for k in d["g"]])


def loss(s, d):
    names = ["lean", "leanFull"]
    r = project(s, d, names)
    b = project(s, d, names, model="boost")
    return np.column_stack(
        [((r[k] + b[k]) / 2 - (d["events"] > 0)) ** 2 for k in names]
    )


def reduce_projects(d, e, mask):
    rows = []
    for v in np.unique(d["g"]):
        i = (d["g"] == v) & mask
        if np.any(i):
            rows.append(e[i].mean(axis=0))
    return np.mean(rows, axis=0)


def gain(x):
    return delta(x[1], x[0])


def rerun(task):
    data, omit = task
    fam = labels(data)
    keep = ~np.isin(fam, omit)
    means = {}
    limited = []
    for k in np.unique(fam[keep]):
        d = take(data, fam == k)
        e = loss(take(data, (fam != k) & keep), d)
        means[k] = reduce_projects(d, e, np.ones(len(e), bool))
        mask = (d["core"][:, 9] == 0) & (d["core"][:, 3] >= 0.7)
        if np.any(mask):
            limited.append(reduce_projects(d, e, mask))
    m = np.mean(list(means.values()), axis=0)
    return {
        "gain": gain(m),
        "loss": list(m),
        "groups": {k: gain(v) for k, v in means.items()},
        "restricted": gain(np.mean(limited, axis=0)),
        "nFamiliesRestricted": len(limited),
    }


def run(data):
    full = rerun((data, []))
    names = sorted(full["groups"])
    best = sorted(names, key=full["groups"].get, reverse=True)[:2]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(rerun, [(data, [g]) for g in names] + [(data, best)]))
    values = np.array([r["gain"] for r in results[:-1]])
    n = len(names)
    se = np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2))
    return tidy(
        {
            "plan": sha256((HERE / "FAMILIES.md").read_bytes()).hexdigest(),
            "full": full,
            "median": np.median(list(full["groups"].values())),
            "omit": dict(zip(names, values, strict=True)),
            "interval": list(
                full["gain"] + np.array([-1, 1]) * se * student.ppf(0.975, n - 1)
            ),
            "best": best,
            "omitBest": results[-1]["gain"],
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "families.json"
    text = (
        json.dumps(run(load(args.folder, junctions=True)), allow_nan=False, indent=2)
        + "\n"
    )
    if args.check:
        if text != path.read_text():
            raise SystemExit("family check differs")
        print("Matched family exclusions.")
    else:
        path.write_text(text)
