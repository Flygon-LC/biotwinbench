"""Freeze an independent set of positions from Codd ST2 without using lung data."""

import bisect
import gzip
import json
from collections import Counter, defaultdict

import openpyxl

from . import selection
from .sources import ROOT, candidates, checked, compatible

CHAIN = (
    "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"
)


def lift(path, positions):
    """GRCh37/38 coordinates are 1-based, UCSC chains use 0-based half-open blocks."""
    wanted = defaultdict(list)
    for c, p in positions:
        wanted[f"chr{c}"].append(p - 1)
    for pp in wanted.values():
        pp.sort()
    results = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for line in f:
            s = line.split()
            if not s:
                continue
            if s[0] == "chain":
                ch = s[2]
                allow = ch in wanted
                same = s[4] == s[9] == "+" and ch == s[7]
                a, b = int(s[5]), int(s[10])
            elif allow:
                n = int(s[0])
                pp = wanted[ch]
                for site in pp[
                    bisect.bisect_left(pp, a) : bisect.bisect_left(pp, a + n)
                ]:
                    results[(int(ch[3:]), site + 1)].append(
                        b + site - a + 1 if same else None
                    )
                if len(s) == 3:
                    a += n + int(s[1])
                    b += n + int(s[2])
    return {k: v[0] for k, v in results.items() if len(v) == 1 and v[0] is not None}


def select(folder):
    checked(
        ROOT / "HOLDOUT.md",
        "cb195e894f80fbf7d71c8b3623138886f87550e9966491f1dd0eead36cd04ad9",
    )
    checked(
        folder / "chain.gz",
        "3830230bea2d5850e61b088edb25ec667eeb08df555a53ec3ac25c2a3542302d",
    )
    checked(
        folder / "codd.xlsx",
        "0bcec2537b7eea0a01e40c7b0b55a47e78d1b977b84793f827bed80cbd2b109f",
    )
    book = openpyxl.load_workbook(folder / "codd.xlsx", read_only=True, data_only=True)
    try:
        raw = list(book["Supplementary Table 2"].values)[3:]
    finally:
        book.close()
    report = Counter()
    pool = []
    for r in raw:
        if (
            r[1] not in range(1, 23)
            or not str(r[2]).startswith("rs")
            or not 0.05 <= r[5] <= 0.95
            or r[4] not in set("ACGT")
        ):
            report["ineligible"] += 1
        else:
            pool.append(r)
    mapped = lift(folder / "chain.gz", {(r[1], r[3]) for r in pool})
    sites = {(r[1], r[2]) for r in candidates()[1] + selection.panel()}
    keep = {}
    for r in sorted(pool, key=lambda r: (r[7], r[2])):
        c = r[1]
        pos = mapped.get((c, r[3]))
        if not pos:
            report["unmapped"] += 1
        elif any(ch == c and abs(p - pos) <= 1000000 for ch, p in sites):
            report["near_previous"] += 1
        elif any(ch == c and abs(p - pos) <= 1000000 for ch, p in keep):
            report["near_selected"] += 1
        else:
            keep[c, pos] = r
    return keep, report


def rebuild(folder):
    from studies.telomere.genetics import sources as g

    keep, report = select(folder)
    g.verify(folder / g.US, g.FILES[g.US][1])
    keys = [
        f"{c}:{p}:{a}:{b}" for c, p in keep for a in "ACGT" for b in "ACGT" if a != b
    ]
    summaries = g.summary(folder / g.US, keys)
    grouped = defaultdict(list)
    for uid, (f, b, se) in summaries.items():
        c, p, ref, alt = uid.split(":")
        row = keep[int(c), int(p)]
        if row[4] in (alt, ref) and compatible(
            f if alt == row[4] else 1 - f, b, se, row[5]
        ):
            grouped[int(c), int(p)].append([uid, f, b, se])
    markers = {}
    for coord, row in keep.items():
        hit = grouped[coord]
        if len(hit) != 1:
            report["ambiguous_or_missing"] += 1
        else:
            markers[row[2]] = [*hit[0], row[7]]
    return {"excluded": dict(report), "markers": markers}


def panel():
    rows = []
    for key, (uid, f, b, se, p) in json.loads((ROOT / "fresh.json").read_text())[
        "markers"
    ].items():
        c, pos, a0, a1 = uid.split(":")
        rows.append(
            ["fresh", int(c), int(pos), key, a0, a1, uid, None, f, None, b, se, p]
        )
    return rows


def study(reverse=False):
    import numpy as np

    from biotwinbench.simulators.telomere_fibrosis import external

    from .replication import REFIT, clean, pair

    checked(
        ROOT / "HOLDOUT.md",
        "cb195e894f80fbf7d71c8b3623138886f87550e9966491f1dd0eead36cd04ad9",
    )
    tr = pair(False)
    if len(tr[0]) != 126:
        raise ValueError("Wrong training panel")
    files = ["fresh_ehr", "fresh_clinical"]
    if not reverse:
        tr = [tr[i] for i in [0, 3, 4, 1, 2, 5, 6, 7, 8, 9]]
    else:
        files = files[::-1]
    a, b = [
        json.loads((ROOT / (label + ".json")).read_text())["aligned"] for label in files
    ]
    rows = panel()
    previous = candidates()[1] + selection.panel()
    data = []
    for r in rows:
        k = r[3]
        if any(r[1] == p[1] and abs(r[2] - p[2]) <= 1000000 for p in previous):
            raise ValueError("Proximity")
        if k not in a or k not in b:
            continue
        sign = 1 if r[8] <= 0.5 else -1
        data.append(
            (
                -sign * r[10],
                sign * a[k][0],
                a[k][1],
                sign * b[k][0],
                b[k][1],
                r[1],
                min(r[8], 1 - r[8]),
                set(r[4:6]) in (set("AT"), set("CG")),
                k,
                r[12],
            )
        )
    x, s, t, y, se, c, f, pal, ids, p = [np.array(v) for v in zip(*data, strict=True)]
    train = [tr[i] for i in [0, 1, 2, 3, 4, 6, 7]]
    args = [s, t, np.zeros(len(x)), f]
    pred = external(train, [x, *args])
    neg = external(train, [-x, *args])
    rng = np.random.default_rng(26012302)
    groups = np.unique(c)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    loss = {k: ((z - y) / se) ** 2 for k, z in pred.items()}

    def delta(u, v):
        return 100 * (1 - u.sum(axis=-1) / v.sum(axis=-1))

    checks = {}
    for m, k in REFIT + [("joint", "zero"), ("joint", "half")]:
        u, v = [
            np.array([loss[label][c == g].sum() for g in groups]) for label in (m, k)
        ]
        checks[k] = {
            "gain": delta(u, v),
            "range": np.quantile(delta(u[draws], v[draws]), [0.025, 0.975]).tolist(),
            "delete_min": min(100 * (1 - (u.sum() - u) / (v.sum() - v))),
        }
    randomized = np.where(
        rng.integers(2, size=(4999, len(x))), pred["joint"], neg["joint"]
    )
    shuffle = (
        1
        + np.count_nonzero(
            np.sum(((randomized - y) / se) ** 2, axis=1) <= loss["joint"].sum() + 1e-10
        )
    ) / 5000
    results = {
        "n": len(x),
        "chromosomes": len(groups),
        "shuffle_p": shuffle,
        "comparisons": checks,
        "matches": {
            k: int((pred[k] * y > 0).sum()) for k in ["blood", "lung", "joint"]
        },
        "mse": {k: v.mean() for k, v in loss.items()},
        "contribution": dict(zip(ids, loss["lung"] - loss["joint"])),
        "sensitivity": {
            k: {"n": int(m.sum()), "gain": delta(loss["joint"][m], loss["lung"][m])}
            for k, m in [
                ("top", np.argsort(np.argsort(p)) < len(p) // 2),
                ("nonpalindromic", ~pal),
            ]
        },
    }
    results["passed"] = (
        len(x) >= 100
        and len(groups) >= 15
        and shuffle < 0.05
        and all(
            v["gain"] >= 5 and v["range"][0] > 0 and v["delete_min"] > 0
            for v in checks.values()
        )
    )
    return clean(results)
