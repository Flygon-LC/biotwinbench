"""Transfer a dimensionless partial association, recalibrating only on training folds."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from studies.telomere.rearrangement import sources

from . import inputs
from .evaluate import HERE, m

PLAN = "bc4da83617b73d30a3aca75df8429e763cfd19d00c80f140ae5026dea29ccc78"
GROUPS = ("uk", "spain", "lines")


def cohorts(folder, download):
    folder = Path(folder).expanduser().resolve()
    (d, _), _ = inputs.read(folder, download)
    if (folder / "paired").is_symlink():
        raise ValueError("Private directory required")
    paths = sources.fetch(folder / "paired", download)
    u, s = sources.uk(paths), sources.spain(paths)
    counts = sources.sheet(paths["clinical"], "Table S3", 3, 487)
    selected = [k for k in sorted(counts) if counts[k][15] != "NA"]
    changes = np.asarray([[counts[k][2], counts[k][3]] for k in selected], float)
    np.testing.assert_array_equal(changes[:, 1], u[:, 5])
    np.testing.assert_array_equal([counts[k][1] for k in selected], u[:, 1])
    xs = [
        np.column_stack([np.log1p(u[:, :2]), u[:, 9:], np.log1p(changes), u[:, 8]]),
        np.column_stack([np.log1p(s[:, :2]), s[:, 7:]]),
    ]
    cancers = [
        np.column_stack([x, np.log(r[:, 4]), np.log(r[:, 3]), r[:, 2]])
        for x, r in zip(xs, [u, s], strict=True)
    ]
    lines = np.column_stack([d["x"], d["y"], d["p"][:, 2]])
    return [*cancers, lines], [np.delete(r, -2, axis=1) for r in cancers] + [
        lines[:, [0, 1, 2, 3, 4, 7]]
    ]


def one(data, weights, folds, rank=False, quadratic=False):
    corr = [m.background(z, w, rank)[0] for z, w in zip(data, weights, strict=True)]
    report = {}
    for i, (z, w, f) in enumerate(zip(data, weights, folds, strict=True)):
        js = [j for j in range(len(data)) if i != j]
        err, offsets = m.visit(z, w, f, [corr[j] for j in js], rank)
        if quadratic:
            if rank:
                raise ValueError("Use unranked inputs for nonlinear models")
            # Do not pass a vector of coefficients fitted on different folds to
            # a single tuner. Each target fold has its own fixed outer offset.
            x, y, p = z[:, :-2], z[:, -2], z[:, -1]
            err[:, 0] = y - m.predict(x, y, f, True, w)[0]
            for k in range(5):
                held = f.outer == k
                for j, v in enumerate(offsets[held][0]):
                    pred = m.predict(x, y, f, True, w, shift=v * p)[0]
                    err[held, j + 1] = y[held] - pred[held]
        mse = w @ err**2
        mae = w @ np.abs(err)
        dest = GROUPS[i]
        r = {"partial": corr[i], "rmse": float((mse[0] / w.sum()) ** 0.5)}
        for col, j in enumerate([i, *js], start=1):
            r["local" if j == i else GROUPS[j]] = {
                "gain": float(100 * (1 - mse[col] / mse[0])),
                "absolute": float(100 * (1 - mae[col] / mae[0])),
                "versus_local": float(100 * (1 - mse[col] / mse[1])),
                "correlation_difference": corr[j] - corr[i],
            }
        report[dest] = r
    return report


def study(data, mode, progress=False):
    rng = np.random.default_rng(6117)
    rank = mode == "rank"

    def split(seed):
        return [m.Splits.create(len(d), seed) for d in data]

    folds = split(6101)
    full = [np.ones(len(d)) for d in data]
    out = one(data, full, folds, rank)
    other = [one(data, full, split(k), rank) for k in range(6102, 6122)]
    draws = []
    for _ in range(1000):
        w = [
            np.bincount(rng.integers(len(z), size=len(z)), minlength=len(z))
            for z in data
        ]
        draws.append(one(data, w, folds, rank))
    for dest, r in out.items():
        r["partial_interval"] = np.percentile(
            [t[dest]["partial"] for t in draws], [2.5, 97.5]
        ).tolist()
        for source, d in r.items():
            if not isinstance(d, dict):
                continue
            d["intervals"] = {
                k: np.percentile(
                    [t[dest][source][k] for t in draws], [2.5, 97.5]
                ).tolist()
                for k in d
            }
            d["seeds"] = np.percentile(
                [t[dest][source]["gain"] for t in other], [0, 100]
            ).tolist()
            if progress:
                print(
                    mode,
                    dest,
                    source,
                    round(d["gain"], 2),
                    np.round(d["intervals"]["gain"], 2),
                    flush=True,
                )
    return out


def build(folder, download=False, progress=False):
    if sha256((HERE / "UNITS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data, negative = cohorts(folder, download)
    quad = one(
        data,
        [np.ones(len(z)) for z in data],
        [m.Splits.create(len(z)) for z in data],
        quadratic=True,
    )
    return {
        "plan": PLAN,
        "quadratic": quad,
        **{
            mode: study(negative if mode == "control" else data, mode, progress)
            for mode in ["linear", "rank", "control"]
        },
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
