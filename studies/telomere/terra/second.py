"""Assess frozen probability forecasts against a second set of archived calls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_junctions import estimate, prepare
from biotwinbench.simulators.telomere_terra import split, weights

from .evaluate import delta, take, tidy
from .families import labels
from .sources import load

HERE = Path(__file__).parent
FILES = {
    "mmc16.xlsx": "8b12a87becd72abd6614a117a387b0c64a389bc99d757859064d77b68937c0e2",
    "mmc21.xlsx": "3d33e9416df8ace1808e8642236f9f67d08d27213ae6808193c06d66142bb4ad",
}


def read(folder, download):
    tabs = []
    for name, digest in FILES.items():
        f = folder / name
        if download and not f.exists():
            with urlopen(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC11293586.1/" + name,
                timeout=60,
            ) as res:
                data = res.read(2000000)
            if sha256(data).hexdigest() != digest:
                raise ValueError("new archive changed")
            with f.open("xb") as out:
                f.chmod(0o600)
                out.write(data)
        if sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError("archive mismatch")
        wb = load_workbook(f, read_only=True, data_only=True)
        try:
            rows = list(wb.active.values)
        finally:
            wb.close()
        if rows[2][11] != "Specimen.ID" or rows[2][2:5] != (
            "count.total",
            "count.neotelo",
            "count.armfusion",
        ):
            raise ValueError("columns changed")
        tab = {}
        for r in rows[3:]:
            if r[11] in tab or r[2] != r[3] + r[4] or min(r[2:5]) < 0:
                raise ValueError("ambiguous readout")
            tab[r[11]] = r[2:5]
        tabs.append(tab)
    if tabs[0].keys() != tabs[1].keys():
        raise ValueError("unmatched specimens")
    return {k: [*v, tabs[1][k][0]] for k, v in tabs[0].items()}


def auc(y, p):
    n = y.sum()
    if min(n, len(y) - n) < 3:
        return None
    return (rankdata(p) @ y - n * (n + 1) / 2) / (n * (len(y) - n))


def predictions(s, t, rng, shuffle):
    a, b = prepare(s, t)
    y = (s["events"] > 0).astype(float)
    w = weights(s["g"])

    def blend(x, key):
        return (
            estimate(a, x, y, w, key) + estimate(a, x, y, w, key, model="boost")
        ) / 2

    base = blend(b, "lean")
    full = blend(b, "leanFull")
    br = estimate(a, b, y, w, "breaks")
    sims = None
    if shuffle:
        groups = [
            j
            for i in split(t["g"])
            for j in np.array_split(i[np.argsort(base[i], kind="stable")], 4)
        ]
        stack = np.tile(b, (999, 1, 1))
        for z in stack:
            for i in groups:
                z[i, 49:] = b[rng.permutation(i), 49:]
        sims = blend(stack.reshape(-1, b.shape[1]), "leanFull").reshape(999, -1)
    return np.column_stack([base, full, br]), sims, blend(b, "leanDNA")


def analyze(d, shuffle):
    fam = labels(d)
    rng = np.random.default_rng(189)
    losses = []
    sim = []
    projects = []
    report = {}
    for label in np.unique(fam):
        i = fam == label
        t = take(d, i)
        p, perms, dna = predictions(
            take({k: v for k, v in d.items() if k != "annotations"}, ~i),
            {k: v for k, v in t.items() if k not in ("events", "annotations")},
            rng,
            shuffle,
        )
        y = t["annotations"] > 0
        err = p - y[:, [0]]
        original = p[:, :2] - (t["events"] > 0)[:, None]
        cols = np.column_stack([original**2, err**2])
        rows = []
        for ids in split(t["g"]):
            rows.append(np.r_[cols[ids].mean(0), err[ids].var(0)])
            results = []
            for yj in y[ids].T:
                aa = auc(yj, p[ids, 0])
                bb = auc(yj, p[ids, 1])
                results.append(None if aa is None else bb - aa)
            # Exploratory after seeing the planned subtype results.
            for yj in y[ids, 1:3].T:
                aa = auc(yj, p[ids, 0])
                bb = auc(yj, dna[ids])
                results.append(None if aa is None else bb - aa)
            projects.append((label, results))
        if shuffle:
            sim.append(((perms - y[:, 0]) ** 2) @ weights(t["g"]))
        avg = np.mean(rows, axis=0)
        losses.append(avg)
        report[label] = delta(avg[3], avg[2])
    z = np.array(losses)

    def detail(i, j):
        a = z[:, i]
        b = z[:, j]
        ix = rng.integers(len(a), size=(5000, len(a)))
        return {
            "gain": delta(a.mean(), b.mean()),
            "interval": list(
                np.percentile(delta(a[ix].mean(1), b[ix].mean(1)), [2.5, 97.5])
            ),
        }

    def rank(i, j=None):
        rows = [
            (k, r[i] - (0 if j is None else r[j]))
            for k, r in projects
            if r[i] is not None and (j is None or r[j] is not None)
        ]
        nums = [
            np.mean([v for label, v in rows if label == k])
            for k in sorted({k for k, _ in rows})
        ]
        out = {"families": len(nums), "projects": len(rows)}
        if len(nums) >= 5:
            out["gain"] = float(np.mean(nums))
            out["interval"] = list(
                np.percentile(
                    rng.choice(nums, size=(5000, len(nums))).mean(1), [2.5, 97.5]
                )
            )
        return out

    totals = d["annotations"][:, 0] > 0
    return {
        "n": len(fam),
        "counts": list(map(int, (d["annotations"] > 0).sum(axis=0))),
        "agreement": np.mean(totals == (d["events"] > 0)),
        "original": list(z.mean(0)[:2]),
        "mse": list(z.mean(0)[2:5]),
        "new": detail(3, 2),
        "centered": detail(6, 5),
        "breaks": detail(3, 4),
        "effects": report,
        "beaten": int((np.mean(sim, axis=0) > z[:, 3].mean()).sum())
        if shuffle
        else None,
        "rank": {
            **{
                k: rank(i)
                for i, k in enumerate(["somatic", "neo", "fusion", "germline"])
            },
            "difference": rank(0, 3),
        },
        "exploratory": {
            "pairedNeoMinusFusion": rank(1, 2),
            "dnaOnlyNeo": rank(4),
            "dnaOnlyFusion": rank(5),
            "dnaOnlyPaired": rank(4, 5),
        },
    }


def run(folder, download):
    d = load(folder, junctions=True, annotations=read(folder, download))
    outcomes = d.pop("annotations")
    full = analyze({**d, "annotations": outcomes}, True)
    if not np.allclose(
        full["original"],
        json.loads((HERE / "families.json").read_text())["full"]["loss"],
        atol=1e-7,
        rtol=0,
    ):
        raise ValueError("original scores changed")
    return tidy(
        {
            "plan": sha256((HERE / "SECOND_CALL.md").read_bytes()).hexdigest(),
            "all": full,
            "restricted": analyze(
                take(
                    {**d, "annotations": outcomes},
                    ~np.isin(labels(d), ["bone", "soft tissue"]),
                ),
                False,
            ),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    path = HERE / "second.json"
    text = json.dumps(run(args.folder, args.download), allow_nan=False, indent=2) + "\n"
    if args.check:
        if text != path.read_text():
            raise SystemExit("second readout differs")
        print("Second annotation matched.")
    else:
        path.write_text(text)
