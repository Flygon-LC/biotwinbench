"""Transport reported association profiles between four populations."""

import argparse
import json
import re
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from biotwinbench.simulators.telomere_population import (
    exact,
    score,
    sensitivity,
    shrink,
    spearman,
)
from studies.telomere.tissues.sources import verify

HERE = Path(__file__).parent
PLAN = "ab2fab44b88bd6cb0c7fb4311dbf0399593cd2efd41627c94694fa1fbceb54f7"
ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "gao.xml": (
        ROOT + "PMC7644901.1/PMC7644901.1.xml",
        "93b5bdc28e63135455f534fd440eaa6df9421b125315501d0faed6e37a3946ac",
    ),
    "lee.xml": (
        ROOT + "PMC12046325.1/PMC12046325.1.xml",
        "b126a4e0691fe79da2a50d2b55d1428e6f6d88ba5e7b8a5f5cfdb154936779f8",
    ),
}
MATCH = {
    "Kidney/renal cell cancer": "Kidney",
    "Large bowel cancer/Colorectal cancer": "Colorectal",
    "Larynx/throat cancer": "Larynx",
    **{
        k + " cancer": k
        for k in (
            "Thyroid",
            "Lung",
            "Bladder",
            "Cervical",
            "Breast",
            "Prostate",
            "Ovarian",
            "Stomach",
        )
    },
}


def read(path, table, index, cases, uk=False, alternate=False):
    doc = ElementTree.parse(path)
    node = doc.find(f".//table-wrap[@id='{table}']")
    mapping = dict(MATCH)
    if alternate:
        del mapping["Large bowel cancer/Colorectal cancer"]
        mapping["Colon cancer/sigmoid cancer"] = "Colorectal"
    out = {}
    for row in node.findall(".//tbody/tr"):
        fields = ["".join(v.itertext()).strip() for v in row]
        site = fields[0]
        if uk:
            site = mapping.get(site)
        if not site or site == "All cancers":
            continue
        match = re.fullmatch(r"([.0-9]+)\s*\(([.0-9]+)–([.0-9]+)\)", fields[index])
        if not match or site in out:
            raise ValueError("Unexpected row")
        if (table, index, site, fields[index]) == (
            "tbl1",
            5,
            "Colorectal",
            "0.97 (0.75–0.1.26)",
        ):
            v, l = np.log([float(k) for k in match.groups()[:2]])
            h = 2 * v - l
        else:
            v, l, h = np.log([float(k) for k in match.groups()])
        if not l < v < h:
            raise ValueError("Invalid odds ratio bounds for " + site)
        out[site] = (
            -v if uk else v,
            (h - l) / 3.92,
            int(fields[cases].replace(",", "")),
        )
    if len(out) != {"T2": 11, "tbl1": 14, "tbl3": 12}[table]:
        raise ValueError("Site inventory changed")
    return out


def pooled(a, b):
    out = {}
    for site, (x, s, m) in a.items():
        y, t, n = b[site]
        w = 1 / s**2
        u = 1 / t**2
        out[site] = ((x * w + y * u) / (w + u), 1 / np.sqrt(w + u), m + n)
    return out


def check(src, dst, absolute=False):
    labels = sorted(src.keys() & dst.keys())
    x, a, _ = np.array([src[k] for k in labels]).T
    y, b, c = np.array([dst[k] for k in labels]).T
    controls = np.c_[
        np.log(c),
        [int(k in ("Breast", "Ovarian", "Cervical", "Prostate")) for k in labels],
    ]
    s = score(x, y, controls)
    out = {
        "sites": labels,
        "rho": float(spearman(x, y)),
        "exact": exact(x, y),
        "regression": s,
    }
    out["uncertainty"] = [sensitivity(x, y, a, b, r) for r in (0, 0.5)]
    post = shrink(x, a)
    out["shrunk"] = None if np.ptp(post) == 0 else float(spearman(post, y))
    out["penalty"] = {str(p): score(x, y, controls, p) for p in (0.01, 1.0)}
    deletion = {}
    for j, k in enumerate(labels):
        keep = np.arange(len(x)) != j
        t = score(x[keep], y[keep], controls[keep])
        deletion[k] = [float(spearman(x[keep], y[keep])), t["mean"], t["adjusted"]]
    out["leave_one_out"] = deletion
    two = [
        float(spearman(np.delete(x, ix), np.delete(y, ix)))
        for ix in combinations(range(len(x)), 2)
    ]
    out["drop_two"] = [min(two), max(two)]
    if absolute:
        out["direct"] = {
            k: 100 * (1 - np.mean((x - y) ** 2) / np.mean((v - y) ** 2))
            for k, v in [
                ("zero", 0),
                ("source_mean", x.mean()),
                ("target_loo_mean", (y.sum() - y) / (len(y) - 1)),
            ]
        }
    out["pass"] = bool(
        out["rho"] > 0.5
        and out["exact"]["tail"] < 0.025
        and min(q[0] for q in out["uncertainty"]) > 0
        and min(s["mean"], s["adjusted"]) >= 5
        and min(s["slopes"].values()) > 0
        and min(min(r) for r in deletion.values()) > 0
    )
    return out


def run(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    root = verify(folder, download, FILES)
    g = root / "gao.xml"
    l = root / "lee.xml"
    panels = {
        "UK": read(g, "T2", 1, 4, True),
        "KCPS": read(l, "tbl1", 2, 1),
        "KoGES": read(l, "tbl1", 5, 4),
        "Japan": read(l, "tbl3", 2, 1),
    }
    contrasts = {
        i + " to " + j: check(panels[i], panels[j]) for i, j in permutations(panels, 2)
    }
    alt = read(g, "T2", 1, 4, True, True)
    narrow = {k: v for k, v in panels["UK"].items() if k != "Larynx"}
    for key in ("KCPS", "KoGES", "Japan"):
        for label, source in [("Alternate", alt), ("Narrow", narrow)]:
            contrasts[label + " to " + key] = check(source, panels[key])
    contrasts["Korea to Japan"] = check(
        pooled(panels["KCPS"], panels["KoGES"]), panels["Japan"], True
    )
    reduced = {k: v for k, v in panels["KoGES"].items() if k != "Colorectal"}
    contrasts["UK to KoGES omit colorectal"] = check(panels["UK"], reduced)
    contrasts["Korea to Japan omit colorectal"] = check(
        pooled(reduced, panels["KCPS"]), panels["Japan"], True
    )
    return {
        "plan": PLAN,
        "amendment": sha256((HERE / "ERRATUM.md").read_bytes()).hexdigest(),
        "comparisons": contrasts,
    }


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return round(float(v), 9) if isinstance(v, (float, np.floating)) else v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "results.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Association study mismatch")
        print("Site association comparisons match.")
    else:
        path.write_text(text)
