"""Compare transfers paired on exactly the same source estimates."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from studies.telomere.clone import joins

from .units import HERE, cohorts, m, sources

PLAN = "82e2eea9a892aa73f1cae7b840e164bc6ab4dc8a0596e85b6969837af79507c3"
NAMES = ("uk", "spain", "lines", "germany")


def inputs(folder, download):
    full, controls = cohorts(folder, download)
    paths = sources.fetch(Path(folder) / "paired")
    for k, r in enumerate(full[:2]):
        named = {"x": r[:, :-3], "normal": r[:, -3], "y": r[:, -2], "z": r[:, -1]}
        if k == 0:
            flags = sources.sheet(paths["clinical"], "Table S26", 3, 487)
            count = sources.sheet(paths["clinical"], "Table S3", 3, 487)
            named["sanger"] = np.array(
                [flags[j][3] is not None for j in sorted(count) if count[j][15] != "NA"]
            )
            joins.uk(paths, named)
        else:
            de, excluded = joins.pcawg(paths, named)
            if excluded or len(de["y"]) != 100:
                raise ValueError("German coverage")
    full.append(np.column_stack([de["x"], de["normal"], de["y"], de["z"]]))
    controls.append(np.delete(full[-1], -2, axis=1))
    small = [
        r[:, [0, 1, -3, -2, -1]] if i != 2 else r[:, [1, -2, -1]]
        for i, r in enumerate(full)
    ]
    return {"full": full, "common": small, "negative": controls}


def measure(data, w, folds, rank):
    rho = [m.background(data[i], w[i], rank)[0] for i in (0, 1)]
    out = []
    for z, c, f in zip(data, w, folds, strict=True):
        errors, _ = m.visit(z, c, f, rho, rank)
        mse = c @ errors**2
        out.append(100 * (1 - mse[2:] / mse[0]))
    g = np.array(out).T
    return np.array(
        [
            [a[1 - j], a[2], a[3], a[1 - j] - a[2], a[1 - j] - a[3]]
            for j, a in enumerate(g)
        ]
    )


def run(data, rank):
    rng = np.random.default_rng(6742)
    folds = [m.Splits.create(len(x)) for x in data]
    p = measure(data, [np.ones(len(x)) for x in data], folds, rank)
    boot = np.array(
        [
            measure(
                data,
                [
                    np.bincount(rng.integers(len(z), size=len(z)), minlength=len(z))
                    for z in data
                ],
                folds,
                rank,
            )
            for _ in range(1000)
        ]
    )
    pct = np.percentile(boot, [2.5, 97.5, 0.625, 99.375], axis=0)
    return {
        name: {
            k: [float(p[i, j]), *pct[:, i, j].tolist()]
            for j, k in enumerate(
                ("leukemia", "lines", "germany", "gap_lines", "gap_germany")
            )
        }
        for i, name in enumerate(NAMES[:2])
    }


def build(folder, download=False, progress=False):
    if sha256((HERE / "GAP.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data = inputs(folder, download)
    d = {"plan": PLAN}
    for key, records in data.items():
        for mode in ("linear", "rank"):
            name = key + "_" + mode
            d[name] = run(records, mode == "rank")
            if progress:
                print(
                    name,
                    np.round(
                        [
                            v["germany"][:3] + v["gap_germany"][:3]
                            for v in d[name].values()
                        ],
                        2,
                    ),
                    flush=True,
                )
    return d


if __name__ == "__main__":
    import sys

    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
