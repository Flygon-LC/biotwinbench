"""Separate TERT RNA check in the SEQC split and COG tumor series."""

import argparse
import csv
import gzip
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from .evaluate import HERE, clean
from .sources import FILES, verify

PLAN = "2964c9913e62b03c78d5075e97a774b66b2c2d55948dd245bb5f50badafcd6c4"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/"
INPUTS = {
    "geo.gz": (
        GEO + "GSE62nnn/GSE62564/matrix/GSE62564_series_matrix.txt.gz",
        "da4e05c3390a59d4fd86707f2f08fd6712f9f526837af28288d6d0294ba45e21",
    ),
    "seq1.gz": (
        GEO + "GSE49nnn/GSE49711/matrix/GSE49711_series_matrix.txt.gz",
        "a916f4353b14951eb62a6cc3b01f9fa248798bf7911b076f8965302c94f8819b",
    ),
    "expression.gz": (
        GEO + "GSE62nnn/GSE62564/suppl/GSE62564_SEQC_NB_RNA-Seq_log2RPM.txt.gz",
        "4a4b51cbda6f81ac50225f67dd690b16711eb3c7063f827626a18896c744b882",
    ),
    "22424629.xlsx": FILES["22424629.xlsx"],
}
TERT = "NM_198253"
PANEL = ["NM_005378", "NM_002417", "NM_002592", "NM_004526", "NM_003600"]


def metadata(path):
    data = [{} for _ in range(498)]
    with gzip.open(path, "rt") as f:
        for r in csv.reader(f, delimiter="\t"):
            if not r:
                continue
            if r[0] == "!Sample_title":
                names = [v.split()[0] for v in r[1:]]
            if r[0] == "!Sample_characteristics_ch1":
                for d, v in zip(data, r[1:], strict=True):
                    if not v:
                        continue
                    k, y = v.split(": ", 1)
                    if k.lower() in d:
                        raise ValueError("Duplicate characteristic")
                    d[k.lower()] = y
    if len(set(names)) != 498:
        raise ValueError("Missing samples")
    return dict(zip(names, data, strict=True))


def design(age, male, stage, risk, amp):
    return [
        np.log1p(age / 365.25),
        age >= 1.5 * 365.25,
        male,
        *[stage == k for k in ("2", "3", "4", "4S")],
        risk,
        amp,
    ]


def load(folder, download=False):
    from openpyxl import load_workbook

    for name, (url, digest) in INPUTS.items():
        verify(folder / name, url, digest, download)
    a = metadata(folder / "seq1.gz")
    b = metadata(folder / "geo.gz")
    with gzip.open(folder / "expression.gz", "rt") as f:
        names = next(f).rstrip().split("\t")[1:]
        if len(names) != 498 or set(names) != a.keys() or a.keys() != b.keys():
            raise ValueError("GEO samples differ")
        table = {}
        for line in f:
            k, values = line.split("\t", 1)
            if not k.startswith("NM_"):
                continue
            row = np.fromstring(values, sep="\t")
            if len(row) != 498 or not np.isfinite(row).all() or k in table:
                raise ValueError("Transcript registration")
            table[k] = row
    cov = []
    event = []
    indices = []
    split = []
    for j, name in enumerate(names):
        u, v = a[name], b[name]
        for k, h in [
            ("sex", "sex"),
            ("age at diagnosis", "age"),
            ("progression", "efs bin"),
            ("death from disease", "os bin"),
        ]:
            if u[k] != v[h]:
                raise ValueError("GEO disagreement")
        risk = u["high risk"] == "1"
        if risk != (v.get("high risk") == "HR") or (u["dataset"] == "1") != (
            v["training/validation"] == "Training"
        ):
            raise ValueError("Risk or split mismatch")
        if u["mycn status"] == "N/A":
            continue
        indices.append(j)
        split.append(u["dataset"] == "1")
        cov.append(
            design(
                float(v["age"]),
                u["sex"] == "M",
                u["inss stage"],
                risk,
                u["mycn status"] == "1",
            )
        )
        event.append([v[k] for k in ("os day", "os bin", "efs day", "efs bin")])
    train = np.array(split)
    indices = np.array(indices)
    controls = matched(table, indices[train])

    def batch(mask):
        ranks = np.column_stack(
            [
                sim.percentiles(table[k][indices[mask]])
                for k in [TERT, *PANEL, *controls]
            ]
        )
        return np.array(cov, float)[mask], np.array(event, float)[mask], ranks

    with closing(
        load_workbook(folder / "22424629.xlsx", read_only=True, data_only=True)
    ) as book:
        rows = [
            r
            for r in book.worksheets[0].iter_rows(min_row=2, values_only=True)
            if r[30] is not None and r[25] != "Unknown"
        ]
        if len({r[0] for r in rows}) != len(rows) or len(rows) != 133:
            raise ValueError("COG registration")
        clinical = np.array(
            [
                design(
                    r[17],
                    r[14] == "Male",
                    r[24].split()[-1].upper(),
                    r[30] == "High Risk",
                    r[25] == "Amplified",
                )
                for r in rows
            ],
            float,
        )
        outcomes = np.array(
            [[r[21], r[20] == "Dead", r[19], r[18] != "Censored"] for r in rows], float
        )
        markers = np.column_stack(
            (sim.percentiles([r[10] for r in rows]), [r[7] == "Positive" for r in rows])
        )
    return (
        batch(train),
        batch(~train),
        (clinical, outcomes, markers),
        batch(np.ones(len(train), bool)),
    )


def matched(table, train):
    keys = list(table)
    a = np.array([table[k][train] for k in keys])
    lo, mid, hi = np.quantile(a, [0.25, 0.5, 0.75], axis=1)
    stats = np.c_[mid, hi - lo]
    dist = np.sum(((stats - stats[keys.index(TERT)]) / stats.std(0)) ** 2, axis=1)
    variable = np.ptp(a, axis=1) > 0
    return [
        keys[j]
        for j in np.argsort(dist, kind="stable")
        if variable[j] and keys[j] != TERT
    ][:250]


def select(data, years=5, first=False, weighted=False, high=False):
    x, t, q = data
    j = 2 if first else 0
    y, w = sim.horizon(t[:, j], t[:, j + 1], years, weighted)
    keep = w > 0
    if high:
        keep &= x[:, 7] == 1
    return x[keep], y[keep], w[keep], q[keep]


def compare(
    train,
    test,
    *,
    years=5,
    first=False,
    weighted=False,
    high=False,
    detail=False,
    penalty=0.05,
    cycle=False,
    square=False,
):
    x, y, w, q = select(train, years, first, weighted)
    a, b, v, z = select(test, years, first, weighted, high)
    if cycle:
        x, a = np.c_[x, q[:, 1:6]], np.c_[a, z[:, 1:6]]
    n = x.shape[1]

    def fit(u, o):
        lam = penalty if penalty is not None else sim.tune(u, y, w)
        model = sim.fit(u, y, w, lam)
        return model, model.probability(o), lam

    _, p, lam = fit(x, a)
    xl, al = np.c_[x, q[:, 0]], np.c_[a, z[:, 0]]
    if square:
        xl, al = np.c_[xl, q[:, 0] ** 2], np.c_[al, z[:, 0] ** 2]
    mod, r, lam2 = fit(xl, al)
    out = {
        "train": len(y),
        "test": len(b),
        "penalties": [lam, lam2],
        "base": sim.measure(b, v, p),
        "linked": sim.measure(b, v, r),
        "comparison": sim.paired(b, v, p, r),
    }
    if detail:
        out["shuffle"] = sim.reassign(
            mod, al, n, 4 * a[:, 1] + 2 * a[:, 7] + a[:, 8], b, v
        )
        if q.shape[1] == 256 and z.shape[1] == 256:
            loss = [
                v @ ((fit(np.c_[x, q[:, j]], np.c_[a, z[:, j]])[1] - b) ** 2)
                for j in range(1, 256)
            ]
            out["panel_single_gains"] = (
                100 * (1 - np.array(loss[:5]) / (v @ ((p - b) ** 2)))
            ).tolist()
            out["as_good"] = int(
                np.sum(np.array(loss[5:]) <= v @ ((r - b) ** 2) + 1e-12)
            )
            out["controls_range"] = np.quantile(
                100 * (1 - np.array(loss[5:]) / (v @ ((p - b) ** 2))),
                [0.025, 0.5, 0.975],
            ).tolist()
    return out


def internal(cog):
    x, y, w, q = select(cog)
    order = np.random.default_rng(9087).permutation(len(y)) % 5

    def cv(data):
        pred = np.zeros(len(y))
        for k in range(5):
            fit = order != k
            pred[~fit] = sim.fit(data[fit], y[fit], w[fit]).probability(data[~fit])
        return pred

    p = cv(x)
    r = cv(np.c_[x, q])
    return {
        "base": sim.measure(y, w, p),
        "combined": sim.measure(y, w, r),
        "comparison": sim.paired(y, w, p, r),
    }


def run(folder, download=False):
    if sha256((HERE / "RNA.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    train, test, cog, allseq = load(folder, download)
    result = {
        "plan": PLAN,
        "sizes": [len(a[0]) for a in (train, test, cog)],
        "reverse": compare(cog, allseq),
        "internal": internal(cog),
        "cycle": compare(train, test, cycle=True),
    }
    for name, data in [("validation", test), ("COG", cog)]:
        d = {
            k: compare(train, data, **kw)
            for k, kw in [
                ("main", {"detail": True}),
                ("weighted", {"weighted": True}),
                ("high", {"high": True}),
                ("square", {"square": True}),
                ("first", {"first": True}),
                ("three", {"years": 3}),
                ("tuned", {"penalty": None}),
                ("light", {"penalty": 0.005}),
                ("heavy", {"penalty": 0.5}),
            ]
        }
        r = d["main"]
        d["met"] = bool(
            r["comparison"]["gain"] > 5
            and r["comparison"]["range"][0] > 0
            and r["linked"]["auc"] > r["base"]["auc"]
            and r["shuffle"]["tail"] < 0.025
            and min(
                d[k]["comparison"]["gain"]
                for k in ("weighted", "tuned", "light", "heavy")
            )
            > 0
            and result["reverse"]["comparison"]["gain"] > 0
        )
        result[name] = d
    result["specificity"] = bool(
        result["cycle"]["comparison"]["range"][0] > 0
        and (result["validation"]["main"]["as_good"] + 1) / 251 <= 0.05
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "rna.json"
    if args.check:
        if content != path.read_text():
            raise SystemExit("RNA changed")
        print("Separate TERT RNA and expression comparison checks reproduced.")
    else:
        path.write_text(content)
