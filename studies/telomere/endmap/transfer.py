"""Test a fixed, two-study map across sequencing and fluorescence assays."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from biotwinbench.simulators.telomere_endmap import end_forecasts, gain, shortest
from studies.telomere.inheritance.evaluate import clean

from .sources import ARMS, FILES, HERE, TABLES, read_table, sheet, verify

PLAN = "deb6e4617dc1e68b1d879d8e8b50be42e1ab776f3b8b9aaade0e6cbbd9d6bd6d"
WISE = "PMC2695537.1.xml"
JAIN = "PMC13195165.1.pdf"
INPUTS = {
    **FILES,
    WISE: (
        f"https://pmc-oa-opendata.s3.amazonaws.com/PMC2695537.1/{WISE}",
        "2e75f3009a91e2a1bbdc65a6bc260cd72d61b24122a2dbbfb95f55127e0b0fee",
    ),
    JAIN: (
        f"https://pmc-oa-opendata.s3.amazonaws.com/PMC13195165.1/{JAIN}",
        "afd880997c925f26ac58459e16848461a284514e1ee9d78360d6f704513c6877",
    ),
}
# Transcribed left to right from page 7, Fig 4a, labels are vector outlines.
ORDER = [
    "3q",
    "16q",
    "20q",
    "17p",
    "12p",
    "17q",
    "9q",
    "19p",
    "21q",
    "22q",
    "7p",
    "19q",
    "9p",
    "15q",
    "20p",
    "11p",
    "18p",
    "16p",
    "6p",
    "2q",
    "5q",
    "1q",
    "11q",
    "10p",
    "10q",
    "14q",
    "4p",
    "1p",
    "6q",
    "8q",
    "18q",
    "2p",
    "8p",
    "7q",
    "5p",
    "12q",
    "13q",
    "4q",
    "3p",
]


def load(directory, download=False):
    root = verify(directory, download, INPUTS)
    table = ElementTree.parse(root / WISE).findall(".//table-wrap")[1]
    wise = {
        f"chr{r[0].text}": [float(c.text) for c in r[1:]]
        for r in table.findall(".//tr")[1:]
    }
    lengths, fish = np.array([wise[a] for a in ARMS]).T
    anatomy = np.column_stack(
        [np.arange(44) % 2, lengths, lengths + lengths[np.arange(44) ^ 1]]
    )
    with ZipFile(root / "trio-source.zip") as z:
        table = sheet(BytesIO(z.read("fig1_source_data.xlsx")), "fig1d")
    if table[0] != ("chr_arm", "GA4K_rank", "Karimian_2024_rank"):
        raise ValueError("Wrong source table")
    ranks = {a: (g, k) for a, g, k in table[1:] if k is not None}
    if (
        len(set(ORDER)) != 39
        or set(ORDER) != {a[3:] for a in ranks} | {"18p"}
        or sorted(k for g, k in ranks.values()) != list(range(1, 39))
    ):
        raise ValueError("Unexpected ranking")
    ids = np.array([i for i, a in enumerate(ARMS) if a in ranks])
    sources = np.array([ranks[ARMS[i]] for i in ids], float)
    jain = np.array([ORDER.index(ARMS[i][3:]) for i in ids])
    sets = {
        "blood": (jain, np.ones(len(ids), bool)),
        "fish": (fish[ids], np.ones(len(ids), bool)),
    }
    for label, f in zip(("fibroblast", "ipsc"), TABLES, strict=True):
        rows = read_table(root / f)
        data = np.array([[r[ARMS[i]] for i in ids] for r in rows.values()])
        y = np.log(data[:, :, 1]).mean(0)
        sets[label] = y, np.ones(len(ids), bool)
        sets[label + "_ten"] = y, data[:, :, 0].min(0) >= 10
    return anatomy[ids], sources, ids, sets


def analyze(anatomy, ranks, ids, y):
    target, preds = end_forecasts(anatomy, ranks, y, ids)
    fixed = preds["fixed"]
    chrom = ids // 2
    nums = np.unique(chrom)
    rng = np.random.default_rng(8934)
    w = rng.multinomial(len(nums), np.full(len(nums), 1 / len(nums)), size=5000)
    weights = w[:, np.searchsorted(nums, chrom)]
    drop = (nums[:, None] != chrom[None, :]).astype(float)
    err = {k: (v - target) ** 2 for k, v in preds.items()}
    res = {}
    for k, e in err.items():
        if k == "fixed":
            continue
        a = err["fixed"]
        cuts = 100 * (1 - (drop @ a) / (drop @ e))
        res[k] = {
            "gain": gain(a, e),
            "paired": np.percentile(
                100 * (1 - (weights @ a) / (weights @ e)), [2.5, 97.5]
            ).tolist(),
            "drop": [min(cuts), max(cuts)],
        }
    rev = np.array(
        [
            np.flatnonzero(ids == (j ^ 1))[0] if (j ^ 1) in ids else i
            for i, j in enumerate(ids)
        ]
    )
    side = ids % 2
    size = anatomy[:, 1]
    strata = side + 2 * (size > np.array([np.median(size[side == s]) for s in side]))
    sims = np.tile(fixed, (9999, 1))
    for s in np.unique(strata):
        mask = strata == s
        sims[:, mask] = rng.permuted(sims[:, mask], axis=1)
    p = (
        1
        + int(
            np.sum(
                np.mean((sims - target) ** 2, axis=1) <= err["fixed"].mean() + 1.0e-12
            )
        )
    ) / 10000
    reverse = gain(err["fixed"], (fixed[rev] - target) ** 2)
    additions = {
        k: gain(err["linked" + k], err["anatomy" + k]) for k in ("", "_quadratic")
    }
    passed = (
        all(
            res[k]["gain"] >= 10 and res[k]["paired"][0] > 0
            for k in ("anatomy", "anatomy_quadratic")
        )
        and reverse > 0
        and p <= 0.05
        and min(additions.values()) > 0
    )
    return {
        "n": len(ids),
        "chromosomes": len(nums),
        "passed": bool(passed),
        "mse": {k: e.mean() for k, e in err.items()},
        "vs": res,
        "add_linear": additions[""],
        "add_quadratic": additions["_quadratic"],
        "swap_gain": reverse,
        "shuffle_p": p,
        "shortest": {
            k: shortest(y) @ shortest(v) / (len(y) // 3) for k, v in preds.items()
        },
        "display": [
            [ARMS[i][3:], a, b, c]
            for i, a, b, c in zip(ids, fixed, target, preds["anatomy"], strict=True)
        ],
    }


def study(directory, download=False):
    if sha256((HERE / "TRANSFER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    anatomy, ranks, ids, sets = load(directory, download)
    results = {
        k: analyze(anatomy[m], ranks[m], ids[m], y[m]) for k, (y, m) in sets.items()
    }
    return {
        "plan": PLAN,
        "passed": all(results[k]["passed"] for k in ("blood", "fish", "fibroblast")),
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    body = (
        json.dumps(clean(study(opt.directory, opt.download)), indent=2, allow_nan=False)
        + "\n"
    )
    dest = HERE / "transfer.json"
    if opt.check:
        if dest.read_text() != body:
            raise SystemExit("Transfer comparison changed")
        print("Transfer comparison matches.")
    else:
        dest.write_text(body)
