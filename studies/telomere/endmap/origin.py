"""Can an optical profile supply extra information across cell-line studies?"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from biotwinbench.simulators.telomere_endmap import (
    consensus,
    percentiles,
    rank_forecast,
)
from studies.telomere.inheritance.evaluate import clean

from .paired import rank
from .sources import ARMS, HERE, verify
from .tail import FILES, series
from .transfer import load

PLAN = "1d34264a350f4cc95587dad94c9f8898194c4382dbb50a0c5191794e8e4c9030"
TABLE = "supp_gr.222422.117_Supplemental_Table_S1.docx"
DOC = {
    TABLE: (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC5668947.1/" + TABLE,
        "376ca67ab8bb3806ac9d18d77626aee61f18592a7430183274fba12e34037c10",
    )
}


def optical(path):
    # Read only the cached text cells of the three IMR90 columns, never run office software.
    with ZipFile(path) as z:
        tree = ElementTree.fromstring(z.read("word/document.xml"))
    rows = [
        ["".join(c.itertext()).strip() for c in row.findall("{*}tc")]
        for row in tree.findall(".//{*}tr")
    ]
    if len(rows) != 55 or rows[1][1:4] != [
        "IMR90-PD17",
        "IMR90-PD45",
        "IMR90-senescence",
    ]:
        raise ValueError("Unknown Table S1")
    n = np.zeros((3, 44))
    t = np.zeros_like(n)
    for row in rows[3:-1]:
        if row[0] in ("Chr-qarm", "Xp/Yp", "Xq/Yq"):
            continue
        idx = ARMS.index("chr" + row[0].split("(")[0])
        for i, text in enumerate(row[1:10:3]):
            if text in ("nd", "nr", "INP", "N/A"):
                continue
            m = re.fullmatch(r"([\d.]+)\s*±\s*[\d.]+\s*\((\d+)\)", text)
            if not m:
                raise ValueError("Unknown format")
            n[i, idx] += int(m[2])
            t[i, idx] += int(m[2]) * float(m[1])
    return t / np.maximum(n, 1), n


def contrast(a, b, ids):
    chrom = ids // 2
    keys, i = np.unique(chrom, return_inverse=True)
    m = len(keys)
    w = np.random.default_rng(3081).multinomial(m, [1 / m] * m, size=10000)[:, i]
    d = (keys[:, None] != chrom).astype(float)

    def pct(z):
        return 100 * (1 - (z @ a.mean(0)) / (z @ b.mean(0)))

    drops = pct(d)
    return {
        "gain": 100 * (1 - a.sum() / b.sum()),
        "paired": np.percentile(pct(w), [2.5, 97.5]).tolist(),
        "drop": [min(drops), max(drops)],
        "by_time": (100 * (1 - a.mean(1) / b.mean(1))).tolist(),
    }


def evaluate(a, ids, stages, base, observed):
    if len(ids) < 10:
        return {"n": len(ids), "skipped": True}
    maps = {k: rank(v) for k, v in base.items()}
    stages = np.stack([rank(x) for x in stages])
    profile = consensus(stages.T)
    chrom = ids // 2
    rev = {int(j): i for i, j in enumerate(ids)}
    preds = {
        **maps,
        "optical": profile,
        "reversed": profile[[rev.get(int(j) ^ 1, i) for i, j in enumerate(ids)]],
        "first": rank(observed[0]),
    }
    preds["sequence"] = base["sequence"]
    preds.update(
        {k: v for k, v in zip(("early", "middle", "late"), stages, strict=True)}
    )
    ys = observed[1:]
    target = np.array(
        [
            [
                percentiles(y[chrom != c], np.array([v]))[0]
                for v, c in zip(y, chrom, strict=True)
            ]
            for y in ys
        ]
    )
    forecasts = {k: (target - v) ** 2 for k, v in preds.items()}
    gains = {"swap": contrast(forecasts["optical"], forecasts["reversed"], ids)}
    controls = np.column_stack(
        [a, preds["sequence"], maps["fibroblast"], maps["unrelated"]]
    )
    for use_first in (False, True):
        z = np.c_[controls, preds["first"]] if use_first else controls
        for quadratic in (False, True):
            tag = ("history" if use_first else "baseline") + ("2" if quadratic else "")
            for key, x in [(tag, z), (tag + "_plus", np.c_[z, profile])]:
                pred = np.stack([rank_forecast(x, y, chrom, quadratic) for y in ys])
                forecasts[key] = (target - pred) ** 2
            gains[tag] = contrast(forecasts[tag + "_plus"], forecasts[tag], ids)
    passed = {
        k: all(gains[k + s]["paired"][0] > 0 for s in ("", "2"))
        and gains["swap"]["gain"] > 0
        for k in ("baseline", "history")
    }
    return {
        "n": len(ids),
        "chromosomes": len(set(chrom)),
        "gains": gains,
        "passed": passed,
        "mse": {k: e.mean() for k, e in forecasts.items()},
    }


def study(folder, download=False):
    if sha256((HERE / "ORIGIN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    a, r, ids, sets = load(folder, download)
    verify(folder, download, {**DOC, **FILES})
    v, n = optical(folder / TABLE)
    first, later = list(FILES)
    hg = series(folder / first, "Replicate")[0, :, 1]
    y = series(folder / later, "Cell_line")[:, :, 1]
    out = {}
    for k, d in (("all", 1), ("ten", 10)):
        keep = n[:, ids].min(0) >= d
        j = ids[keep]
        base = {
            "sequence": consensus(np.stack([rank(c) for c in r[keep].T], axis=1)),
            "fibroblast": sets["fibroblast"][0][keep],
            "unrelated": hg[j],
        }
        out[k] = evaluate(a[keep], j, v[:, j], base, y[:, j])
    return {"plan": PLAN, "results": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = (
        json.dumps(clean(study(o.directory, o.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "origin.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Optical comparison changed")
        print("Optical comparison matches.")
    else:
        path.write_text(body)
