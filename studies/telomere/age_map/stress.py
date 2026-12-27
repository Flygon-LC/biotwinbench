"""Compare alternative measurement methods, other traits and the reverse direction."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from biotwinbench.simulators.telomere_age_map import fractional, nested
from studies.telomere.endmap.imaging import ARMS as ALL
from studies.telomere.endmap.imaging import tissue
from studies.telomere.inheritance.evaluate import clean

from .evaluate import weights
from .sources import ARMS, BOOK, HERE, WISE, sheet, sources, table

PLAN = "b83f79f8a5128daecd60eb96f56c909087e9756fa091bf867176098129702be8"


def comparison(y, forecast, base, w):
    a, b = (forecast - y) ** 2, (base - y) ** 2
    return {
        "gain": 100 * (1 - a.sum() / b.sum()),
        "range": np.percentile(100 * (1 - (w @ a) / (w @ b)), [2.5, 97.5]).tolist(),
        "rmse": np.sqrt(a.mean()),
        "baseline": np.sqrt(b.mean()),
    }


def study(folder, download=False):
    if sha256((HERE / "STRESS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed follow-up")
    d = sources(folder, download)
    c = d["chrom"]
    w = weights(c)
    y = -d["age"][:, 5]
    child = d["child"]
    wise = ElementTree.parse(folder / WISE).findall(".//table-wrap")[1]
    fish = {"chr" + r[0].text: float(r[2].text) for r in wise.findall(".//tr")[1:]}
    profiles = {
        "wise": np.array([fish[k] for k in ARMS]),
        "healthy": tissue(folder, download)[0, [ALL.index(k) for k in ARMS]],
    }
    with ZipFile(folder / "trio-source.zip") as z:
        rows = sheet(BytesIO(z.read("sfig1_source_data.xlsx")), "sfig1hij")
    sd = np.array(
        [
            np.std([v for k, v, r in rows[1:] if r == "child" and k == arm], ddof=1)
            for arm in ARMS
        ]
    )

    def against_mean(x, target):
        return comparison(
            target, fractional(x, target, c), fractional(np.ones(len(x)), target, c), w
        )

    controls = np.column_stack(
        [d["anatomy"], d["child_count"], d["age"][:, 0], sd, *profiles.values()]
    )
    extra = {}
    for mode, q in [("linear", False), ("quadratic", True)]:
        extra[mode] = comparison(
            y, nested(np.c_[controls, child], y, c, q), nested(controls, y, c, q), w
        )
    alt = {}
    for name, t in [
        ("age", y),
        ("sex", table(folder / BOOK, 5)[:, 4]),
        ("smoking", table(folder / BOOK, 6)[:, 4]),
        ("standardized", -d["age"][:, 1]),
    ]:
        alt[name] = against_mean(child, t)
    line = np.zeros_like(y)
    for k in np.unique(c):
        mask = c != k
        line[~mask] = np.polyval(np.polyfit(sd[mask], y[mask], 1), sd[~mask])
    reverse = {}
    for label, t in [
        ("difference", child - d["parent"]),
        ("standardized", -d["source_r"]),
    ]:
        reverse[label] = {
            key: against_mean(x, t) for key, x in {"aou": y, **profiles}.items()
        }
    return {
        "plan": PLAN,
        "imaging": {key: against_mean(x, y) for key, x in profiles.items()},
        "expanded": extra,
        "other_targets": alt,
        "vs_sd": comparison(y, fractional(child, y, c), line, w),
        "reverse": reverse,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(
            clean(study(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "stress.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Follow-up changed")
        print("Cross-method checks match.")
    else:
        path.write_text(text)
