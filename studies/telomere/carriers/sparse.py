"""Post-scoring checks of rare-count transfer and published lung burden estimates."""

import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.special import expit

from biotwinbench.simulators.telomere_carriers import borrow, deviance

from . import sources as src
from .evaluate import inputs, num


def simulation(panel, dest):
    x, o, y, n, f = inputs(panel, dest)
    other = "US" if dest == "UK" else "UK"
    s = np.array([r[other][1] for r in panel])
    m = src.DENOM[other][1]
    pf = np.array([r["id"] == 2 for r in panel])
    cases = {
        "sparse": (0.1, 1.5),
        "narrow": (1.0, 0.5),
        "wide": (1.0, 1.5),
        "one_percent": (0.01, 1.5),
        "half": (0.5, 1.5),
        "sd1": (0.1, 1.0),
        "sd2": (0.1, 2.0),
    }
    pred = {k: borrow(x[:, 1], s, m, o, *v) for k, v in cases.items()}
    pred.update(
        control=expit(o), direct=expit(o + x[:, 5]), lung_only=expit(o + x[:, 5] * pf)
    )
    loss = {k: deviance(y, n, v) for k, v in pred.items()}
    rows = {}
    for k, v in loss.items():
        a = loss["sparse"]
        mask = np.stack([f != g for g in np.unique(f)])
        drop = 100 * (1 - mask @ a / (mask @ v))
        rows[k] = {
            "deviance": num(v.sum()),
            "without_fibrosis": num(v[~pf].sum()),
            "mae": num(100 * np.mean(abs(pred[k] - y / n))),
            "lowest_gain": num(drop.min()),
            "highest_gain": num(drop.max()),
            "fibrosis_count": num(n * pred[k][pf].item()),
        }
    return rows


def burden(folder):
    def table(file, index):
        with ZipFile(Path(folder) / file) as arc:
            t = ET.fromstring(arc.read("word/document.xml")).findall(".//{*}tbl")[index]
            return [
                ["".join(x.itertext()).strip() for x in r.findall("{*}tc")]
                for r in t.findall("{*}tr")
            ]

    def unpack(s):
        parts = list(map(float, re.findall(r"\d+(?:\.\d+)?", s)))
        if len(parts) != 3 or not 0 < parts[1] < parts[0] < parts[2]:
            raise ValueError("Unexpected odds ratio format")
        return parts

    def mean(a, b):
        z = np.log([a, b])
        weights = 1 / ((z[:, 2] - z[:, 1]) / 3.92) ** 2
        est = np.average(z[:, 0], weights=weights)
        return [num(np.exp(est + k / np.sqrt(weights.sum()))) for k in [0, -1.96, 1.96]]

    t = table("plos.docx", 2)
    us, uk = map(unpack, [t[5][4], t[5][8]])
    pool = mean(us, uk)
    liver = float(np.sqrt(unpack(t[6][4])[0] * unpack(t[6][8])[0]))
    guesses = {
        "pool": pool[0],
        "US": us[0],
        "UK": uk[0],
        "null": 1.0,
        "liver": num(liver),
    }

    def compare(row, k):
        if row[k] == "-":
            return None
        target = unpack(row[k])
        errors = {
            name: num(abs(np.log(pred / target[0]))) for name, pred in guesses.items()
        }
        return {"target": target, "absolute_log_error": errors}

    gene = table("extra.docx", 14)[5:]
    subset = table("extra.docx", 13)[-6:]
    if gene[0][0] != "TERT" or subset[0][0] != "TERT":
        raise ValueError("Wrong gene")
    return {
        "predictions": guesses,
        "pool": pool,
        "burden": {r[1]: compare(r, 6) for r in gene},
        "collapsed": {r[1]: compare(r, 8) for r in subset if r[1]},
    }


def study(panel, folder):
    src.verify(
        src.ROOT / "SPARSE.md",
        "2b7d2dbf15a2f2f356886f88138f67d78a3e8c760ca4b121d0aef4c1f12e185d",
    )
    return {
        "forecasts": {d: simulation(panel, d) for d in src.DENOM},
        "external": burden(folder),
    }
