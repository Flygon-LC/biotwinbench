"""Cross-gene stress test using a separate lung case-control study."""

import re
from itertools import permutations
from xml.etree import ElementTree as ET

import numpy as np
import openpyxl
from scipy.stats import spearmanr

from biotwinbench.simulators.telomere_carriers import gene_holdout

from . import sources
from .evaluate import num

KNOWN = {"TERT", "RTEL1", "PARN"}
FEATURES = {
    "flag": [2],
    "freq": [0, 1],
    "freq_short": [0, 1, 4],
    "prior": [0, 1, 2],
    "prior_short": [0, 1, 2, 4],
    "unsigned": [0, 1, 2, 3],
    "unsigned_short": [0, 1, 2, 3, 4],
}
LINKS = [
    ("freq_short", "freq"),
    ("prior_short", "prior"),
    ("unsigned_short", "unsigned"),
] + [("prior_short", b) for b in ("flag", "mean", "null")]


def read(folder):
    sources.verify(
        sources.ROOT / "GENES.md",
        "34dd65693d22c3829849d7cdc2eb9e6160229e54a1791c0260dc63f6fe954cf4",
    )
    t = ET.parse(folder / "dressen.xml").findall(".//table-wrap")[3]
    if "4a" not in t.findtext("label", ""):
        raise ValueError("Missing Table 4a")
    book = openpyxl.load_workbook(folder / "codd.xlsx", read_only=True, data_only=True)
    try:
        blood = {r[1]: r for r in list(book["Supplementary Table 7"].values)[3:]}
    finally:
        book.close()
    rows = {}
    excluded = {}
    for row in t.findall(".//tr")[1:]:
        cells = ["".join(c.itertext()).replace("⋅", ".") for c in row]
        gene = cells[0].split()[0]
        if gene not in blood or cells[9] == "N/A":
            excluded[gene] = (
                "no blood match" if gene not in blood else "no lung estimate"
            )
            continue
        r = blood[gene]

        def triple(s):
            a, b, c = map(float, re.findall(r"-?\d+(?:\.\d+)?", s))
            if not b <= a <= c:
                raise ValueError(s)
            return [a, b, c]

        rows[gene] = {
            "blood": triple(r[2]),
            "n": int(r[5] + r[6]),
            "frequency": float(cells[7].strip("%")) / 100,
            "lung": triple(cells[9]),
        }
    if len(rows) != 10 or len(excluded) != 10:
        raise ValueError("Changed crosswalk")
    return rows, excluded


def fit(x, y, k):
    pred = {"null": np.zeros(len(y)), "mean": (y.sum() - y) / (len(y) - 1)}
    pred.update({key: gene_holdout(x[:, idx], y, k) for key, idx in FEATURES.items()})
    return pred, {key: (v - y) ** 2 for key, v in pred.items()}


def gain(a, b):
    return 100 * (1 - a.sum(axis=-1) / b.sum(axis=-1))


def study(folder):
    rows, excluded = read(folder)
    x = np.array(
        [
            [
                np.log(r["frequency"]),
                np.log(r["n"]),
                float(g in KNOWN),
                abs(r["blood"][0]),
                -r["blood"][0],
            ]
            for g, r in rows.items()
        ]
    )
    y = np.log([r["lung"][0] for r in rows.values()])
    pred, e = fit(x, y, 1.0)
    compare = {}
    rng = np.random.default_rng(260122)
    draw = rng.integers(len(y), size=(10000, len(y)))
    for a, b in LINKS:
        compare[a + "_vs_" + b] = {
            "gain": num(gain(e[a], e[b])),
            "range": [
                num(v)
                for v in np.quantile(gain(e[a][draw], e[b][draw]), [0.025, 0.975])
            ],
        }

    def drop(keep):
        _, v = fit(x[keep], y[keep], 1.0)
        return num(gain(v["prior_short"], v["prior"]))

    drops = {g: drop(np.arange(len(x)) != i) for i, g in enumerate(rows)}
    drops["all_known"] = drop(x[:, 2] == 0)
    # Exactly 3! x 7! permutations, including the observed assignment.
    group = np.where(x[:, 2] == 1)[0]
    rest = np.where(x[:, 2] == 0)[0]
    orders = np.empty((30240, 10), int)
    orders[:, group] = np.repeat(list(permutations(group)), 5040, axis=0)
    orders[:, rest] = np.tile(list(permutations(rest)), (6, 1))
    hits = 0
    for seq in np.array_split(orders, 30):
        z = np.broadcast_to(x, (*seq.shape, 5)).copy()
        z[:, :, 3:] = x[seq, 3:]
        forecast = gene_holdout(z[:, :, FEATURES["prior_short"]], y)
        hits += int(
            (((forecast - y) ** 2).sum(axis=1) <= e["prior_short"].sum() + 1e-10).sum()
        )
    rho = num(spearmanr(x[:, 4], y).statistic)
    for i, r in enumerate(rows.values()):
        r["log_errors"] = {k: num(v[i] - y[i]) for k, v in pred.items()}
    return {
        "rows": rows,
        "excluded": excluded,
        "rank": rho,
        "compare": compare,
        "drop": drops,
        "as_good": hits,
        "assignments": len(orders),
        "shuffle_p": num(hits / len(orders)),
        "sensitivity": {
            str(k): {key: num(v.mean()) for key, v in fit(x, y, k)[1].items()}
            for k in [0.1, 1.0, 10.0]
        },
        "passes": bool(
            rho > 0
            and all(r["gain"] >= 10 for r in compare.values())
            and min(drops.values()) > 0
            and hits / len(orders) < 0.05
            and compare["prior_short_vs_prior"]["range"][0] > 0
        ),
    }
