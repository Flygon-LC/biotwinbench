"""External measurement check on published aggregate cell-line annotations."""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .evaluate import delta, tidy

HERE = Path(__file__).parent
FILES = {
    "mmc2.xlsx": (
        "PMC11293586.1/mmc2.xlsx",
        "646e256591d55db92ce0e5c2ddda0f6ce19aed5870eb79a3008ee6e359e08e56",
    ),
    "mmc3.xlsx": (
        "PMC11293586.1/mmc3.xlsx",
        "23e88c63fc730c101390191588be1a1381029ffbe75bb3ba71d8e9221c9973ff",
    ),
    "elife.xlsx": (
        "PMC8530513.1/elife-66198-supp1.xlsx",
        "7ac81ee557ba8aedb834c7565602a42a4e5245cf6d48866866860ffe29e3c0ab",
    ),
}


def load(folder, download):
    def sheet(name):
        loc, expected = FILES[name]
        path = folder / name
        if download and not path.exists():
            with urlopen(
                "https://pmc-oa-opendata.s3.amazonaws.com/" + loc, timeout=90
            ) as res:
                data = res.read(9000000)
            if sha256(data).hexdigest() != expected:
                raise ValueError("new download changed")
            with path.open("xb") as out:
                path.chmod(0o600)
                out.write(data)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("file changed")
        with closing(load_workbook(path, read_only=True, data_only=True)) as w:
            return list(w.active.values)

    sample = sheet("mmc2.xlsx")[3:]
    events = sheet("mmc3.xlsx")[3:]
    lines = sheet("elife.xlsx")
    if (
        lines[4][25] != "GDSC_WES_Telseq_log2_corrected"
        or lines[4][22] != "CCLE_WGS_Telseq_log2"
    ):
        raise ValueError("measurement columns")
    ids = {r[0]: (r[1], r[2]) for r in sample}
    names = {r[2] for r in sample}
    calls = {k: set() for k in names}
    skipped = []
    for r in events:
        if r[0] not in ids:
            skipped.append(r[26])
            continue
        if ids[r[0]] != (r[22], r[26]) or r[19] not in ["neotelomere", "arm_fusion"]:
            raise ValueError("inconsistent annotations")
        calls[r[26]].add(r[19])
    data = [r for r in lines[5:] if r[1] in names]
    if not (
        len(ids)
        == len(names)
        == len(data)
        == len({r[0] for r in data})
        == len({r[1] for r in data})
        == 326
        and len(skipped) == 5
        and len(set(skipped) - names) == 1
    ):
        raise ValueError("line roster changed")
    x = np.asarray(
        [
            [
                r[6],
                np.log1p(float(r[8])),
                r[117],
                *r[98:101],
                {"male": 1, "female": 0, "nan": np.nan}[r[7]],
                *[r[j] != "WT" for j in (31, 34, 37)],
                r[83],
                r[25],
                r[22],
            ]
            for r in data
        ],
        dtype=float,
    )
    y = np.asarray(
        [[k in calls[r[1]] for k in ("neotelomere", "arm_fusion")] for r in data]
    )
    return x, y, np.array([r[5] for r in data])


def scale(a, b):
    med = np.nanmedian(a, axis=0)
    if not np.isfinite(med).all():
        raise ValueError("no training measurements")

    def fill(v):
        return np.column_stack((np.where(np.isnan(v), med, v), np.isnan(v)))

    x, z = fill(a), fill(b)
    ix = [0, 1, 2, 3, 4, 5, a.shape[1] - 1]
    lo, hi = np.percentile(x[:, ix], [1, 99], axis=0)
    for v in (x, z):
        v[:, ix] = np.clip(v[:, ix], lo, hi)
    sd = x.std(0)
    sd[sd < 1e-8] = 1
    return (x - x.mean(0)) / sd, (z - x.mean(0)) / sd


def logistic(alpha, **kwargs):
    """scikit-learn before 1.10 takes the inverse penalty strength."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=alpha, **kwargs)
    return LogisticRegression(C=1 / alpha if alpha else np.inf, **kwargs)


def folds(x, y, g, mode, shuffle):
    p = np.zeros((len(y), 2, 2))
    null = np.zeros((999, len(y))) if shuffle else None
    rng = np.random.default_rng(497)
    for site in np.unique(g):
        i = g == site
        a, b = scale(x[~i], x[i])
        for k in range(2):
            for full in range(2):
                mask = np.ones(a.shape[1], bool)
                if not full:
                    mask[[x.shape[1] - 1, -1]] = False
                clf = (
                    GradientBoostingClassifier(
                        n_estimators=80,
                        max_depth=2,
                        min_samples_leaf=12,
                        learning_rate=0.04,
                        random_state=14,
                    )
                    if mode == "boost"
                    else logistic(
                        alpha=float(mode) * len(a), tol=1e-10, max_iter=400
                    )
                )
                clf.fit(a[:, mask], y[~i, k])
                p[i, k, full] = clf.predict_proba(b[:, mask])[:, 1]
                if shuffle and k == 0 and full:
                    j = x.shape[1] - 1
                    draws = rng.permuted(
                        np.broadcast_to(b[:, j], (999, len(b))), axis=1
                    )
                    stacked = np.broadcast_to(b, (999, *b.shape)).copy()
                    stacked[:, :, j] = draws
                    null[:, i] = clf.predict_proba(stacked.reshape(-1, b.shape[1]))[
                        :, 1
                    ].reshape(999, len(b))
    return p, null


def contrast(y, p):
    n = y.sum(axis=0)
    if np.any((n == 0) | (n == len(y))):
        return None
    ranks = rankdata(p, axis=0)
    return np.sum((ranks[:, :, 1] - ranks[:, :, 0]) * y, axis=0) / (n * (len(y) - n))


def report(x, y, g, mode="0.1", shuffle=False):
    p, null = folds(x, y, g, mode, shuffle)
    losses = (p - y[:, :, None]) ** 2
    err = losses.mean(0)

    def metrics(ix):
        v = contrast(y[ix], p[ix])
        if v is None:
            return None
        z = losses[ix].mean(0)
        return np.r_[delta(z[:, 1], z[:, 0]), v, v[0] - v[1]]

    ix = np.arange(len(y))
    point = metrics(ix)
    groups = [ix[g == k] for k in np.unique(g)]
    rng = np.random.default_rng(4017)
    out = {
        "n": len(y),
        "sites": len(groups),
        "counts": y.sum(0).tolist(),
        "brier": err.tolist(),
        "gains": point.tolist(),
    }
    if shuffle:
        out["beaten"] = int(np.sum(((null - y[:, 0]) ** 2).mean(1) > err[0, 1]))
        out["directions"] = {
            str(g[i[0]]): np.sign(
                losses[i, 0, 0].mean() - losses[i, 0, 1].mean()
            ).item()
            for i in groups
        }
    if mode == "0.1":
        values = []
        for draw in rng.integers(len(groups), size=(5000, len(groups))):
            row = metrics(np.concatenate([groups[k] for k in draw]))
            if row is not None:
                values.append(row)
        out["draws"] = len(values)
        out["interval"] = np.percentile(values, [2.5, 97.5], axis=0).T.tolist()
        same = [
            contrast(y[i], p[i])
            for i in groups
            if np.min(np.minimum(y[i].sum(0), len(i) - y[i].sum(0))) >= 3
        ]
        out["eligible"] = len(same)
        out["within"] = np.mean(same, axis=0).tolist() if same else None
    return out


def run(folder, download):
    x, y, g = load(folder, download)
    paired = np.isfinite(x[:, -2])
    if paired.sum() != 284 or not np.isfinite(x[:, -1]).all():
        raise ValueError("assay coverage")
    no_extremes = paired & ~np.isin(g, ["bone", "soft_tissue"])
    result = {"plan": sha256((HERE / "LINES.md").read_bytes()).hexdigest()}
    for name, mask, col in [
        ("exome", paired, -2),
        ("filtered", no_extremes, -2),
        ("genome", paired, -1),
        ("complete", np.ones(len(g), bool), -1),
    ]:
        a = np.column_stack((x[:, :-2], x[:, col]))
        for mode in ["0.1", "0.01", "boost"] if name == "exome" else ["0.1"]:
            result[name if mode == "0.1" else mode] = report(
                a[mask], y[mask], g[mask], mode, name == "exome" and mode == "0.1"
            )
    return tidy(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "lines.json"
    txt = json.dumps(run(args.folder, args.download), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("cell-line comparison differs")
        print("Matched cell-line comparison.")
    else:
        path.write_text(txt)
