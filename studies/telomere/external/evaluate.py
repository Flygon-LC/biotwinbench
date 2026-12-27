"""Retrospective transfer to two additional tumor collections."""

import argparse
import json
import os
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators import telomere_clinical as sim
from biotwinbench.simulators import telomere_external as link
from studies.telomere.assay_transfer import evaluate as ev

HERE = Path(__file__).parent
PLAN = "e2653919eb9397adeae637471a6862b71fd6a9a4b917e4879126c8183d5de721"
FILE = "gky297_supp.zip"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC6007693.1/" + FILE
DIGEST = "adfd00b82c6400ee635ffdec8e2fcc2c8a7b2f0ebaebae18a14c6ac709920e47"
GROUPS = ("PanNET", "melanoma")


def load(folder, download=False):
    sources = [a[:, 1:3] for a in ev.load(folder, download)]
    ev.sources.verify(folder / FILE, URL, DIGEST, download)
    with (
        ZipFile(folder / FILE) as z,
        closing(
            load_workbook(
                BytesIO(z.read("Supplementary Table 2.xlsx")),
                data_only=True,
                read_only=True,
            )
        ) as wb,
    ):
        r = list(wb.active.values)
    if r[2][21:23] != ("rel. TL (log2(T/N))", "TMM") or r[2][2] != "TTAGGG":
        raise ValueError("Unexpected header")
    seen = set()
    items = {k: [] for k in GROUPS}
    for row in r[3:]:
        if row[0] is None and row[1] is None:
            continue
        if not row[0] or row[0] in seen or row[22] not in ("ALT +ve", "ALT -ve"):
            raise ValueError("Unexpected record")
        seen.add(row[0])
        items[row[1]].append([row[21], *row[2:21], row[22] == "ALT +ve"])
    groups = [np.array(items[k], float) for k in GROUPS]
    if [(len(a), a[:, -1].sum()) for a in groups] != [(86, 32), (81, 11)]:
        raise ValueError("Unexpected counts")
    return sources, groups


def predict(sources, dest, extended=False, penalty=0.05):
    x = np.vstack(sources)
    y = x[:, -1]
    if not extended:
        dest = dest[:, [0, -1]]
    p, m = link.train(x[:, :-1], y, dest[:, :-1], extended, penalty)
    if not extended:
        p.update(
            hard=(dest[:, 0] > ev.hard(x[:, 0], y)).astype(float),
            prevalence=np.full(len(dest), y.mean()),
        )
    return p, m


def gain(p, y, extended):
    loss = {k: np.mean((v - y) ** 2) for k, v in p.items()}
    key = "joint" if extended else "amount"
    if not extended:
        loss["oracle"] = np.var(y)
    return {
        k: 100 * (1 - loss[key] / v) if v > 0 else None
        for k, v in loss.items()
        if k != key
    }


def study(sources, target, index, extended=False):
    y = target[:, -1]
    p, m = predict(sources, target, extended)
    if not extended:
        np.testing.assert_allclose(
            p["amount"], link.frozen(target[:, 0]), rtol=0, atol=1e-10
        )
        p["amount"] = link.frozen(target[:, 0])
    point = gain(p, y, extended)
    detail = {
        k: sim.measure(y, np.ones(len(y)), v) | {"mean": v.mean()} for k, v in p.items()
    }
    rng = np.random.default_rng(621 + index)
    rep = []
    for _ in range(2000):
        *a, b = [s[rng.integers(len(s), size=len(s))] for s in [*sources, target]]
        if any(len(np.unique(s[:, -1])) < 2 for s in [*a, b]):
            continue
        z, _ = predict(a, b, extended)
        rep.append(gain(z, b[:, -1], extended))
    if len(rep) < 1900:
        raise ValueError("Too few valid fits")
    ranges = {
        k: np.quantile([d[k] for d in rep if d[k] is not None], [0.025, 0.975]).tolist()
        for k in point
    }
    report = {
        "n": len(y),
        "positive": int(sum(y)),
        "scores": detail,
        "gain": point,
        "ranges": ranges,
        "valid": len(rep),
    }
    if extended:
        tail = link.matched_shuffle(m["joint"], target[:, :-1], y, 970 + index)
        tuned = gain(predict(sources, target, True, None)[0], y, True)
        report.update(
            tail=tail,
            tuned=tuned,
            passed=bool(
                tail < 0.025
                and all(
                    point[k] > 5 and ranges[k][0] > 0 and tuned[k] > 0 for k in point
                )
            ),
        )
    else:
        alone = [gain(predict([a], target)[0], y, False)["oracle"] for a in sources]
        alt = [
            gain(predict(sources, target, False, v)[0], y, False)["oracle"]
            for v in (0.005, 0.5)
        ]
        report.update(
            oracle=np.var(y),
            alone=alone,
            penalties=alt,
            passed=bool(
                point["oracle"] > 10
                and ranges["oracle"][0] > 0
                and detail["amount"]["auc"] > 0.75
                and min(alone) > 0
            ),
        )
    return report


def run(folder, download):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Analysis changed")
    src, dst = load(folder, download)
    out = {"plan": PLAN}
    for key, extended in [("frozen", False), ("pattern", True)]:
        row = {
            name: study([dst[1 - i]] if extended else src, dst[i], i, extended)
            for i, name in enumerate(GROUPS)
        }
        row["both"] = all(d["passed"] for d in row.values())
        out[key] = row
    return ev.clean(out)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "results.json"
    content = (
        json.dumps(run(args.folder, args.download), allow_nan=False, indent=2) + "\n"
    )
    if args.check:
        if path.read_text() != content:
            raise ValueError("Saved results changed")
        print("Frozen transfer and pattern refits reproduced.")
    else:
        path.write_text(content)
