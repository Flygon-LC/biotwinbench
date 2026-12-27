"""Stress the fully external comparison, retaining alternative estimators."""

import argparse
import json
import re
from hashlib import sha256
from itertools import combinations, permutations
from math import factorial
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from biotwinbench.simulators.telomere_population import heldout, spearman

from .evaluate import FILES, HERE, ROOT, clean, pooled, read, verify

PLAN = "4117d2b23e70a11db05b34b3b151e2fb6278a490b12b547334dad6d100d8613d"
INPUTS = {
    "lee.xml": FILES["lee.xml"],
    "samavat.xml": (
        ROOT + "PMC10693991.1/PMC10693991.1.xml",
        "079e6760818651aa7e7452fb4cb8bea1a30cac2009935ebc6cd4cd850133ca07",
    ),
}
METHODS = ("IVW", "Egger", "median", "mode")


def count_errors(x, y):
    """Meet in the middle. Enumerate all assignments of the first half.

    For every distinct partition count the complementary permutations below
    the remaining loss by binary search. Midranks play no role here.
    """
    n = len(x)
    if not 2 <= n <= 11 or len(y) != n:
        raise ValueError("Invalid overlap")
    split = n // 2
    loss = (x[:, None] - y) ** 2
    cutoff = loss.trace() + 1e-12

    def part(v, cols):
        p = np.asarray(list(permutations(cols)))
        return v[np.arange(len(cols)), p].sum(1)

    total = 0
    for first in combinations(range(n), split):
        a = part(loss[:split], first)
        b = part(loss[split:], sorted(set(range(n)) - set(first)))
        total += int(np.searchsorted(np.sort(b), cutoff - a, side="right").sum())
    return {"count": total, "total": factorial(n), "fraction": total / factorial(n)}


def alternatives(path, base):
    a, b, c = base
    doc = ElementTree.parse(path)
    out = {"IVW": base}
    bad = []
    for j, method in enumerate(METHODS[1:]):
        group = [{}, {}, {}]
        for table, col in [("tbl2", 2 + j), ("tbl3", 4 + j)]:
            block = 2 if table == "tbl3" else None
            for r in doc.findall(f".//table-wrap[@id='{table}']//tbody/tr"):
                site = "".join(r[0].itertext()).strip()
                if site in ("KCPS-II", "KoGES"):
                    block = int(site == "KoGES")
                    continue
                if site == "All cancers":
                    continue
                s = "".join(r[col].itertext()).strip()
                value, lo, hi = np.log([float(v) for v in re.findall(r"\d+\.\d+", s)])
                if (method, block, site, s) == ("Egger", 1, "Lung", "0.24 (0.88–1.74)"):
                    # Invalid CI. Drop the site from both source panels below.
                    group[block][site] = None
                    continue
                if not lo < value:
                    raise ValueError((site, j, block, "bad lower"))
                if not hi > value:
                    bad.append((method, site, block))
                    hi = 2 * value - lo
                group[block][site] = (value, (hi - lo) / 3.92, base[block][site][2])
        if any(
            sub.keys() != original.keys()
            for sub, original in zip(group, [a, b, c], strict=True)
        ):
            raise ValueError("Missing sites")
        if method == "Egger":
            for panel in group[:2]:
                del panel["Lung"]
        out[method] = group
    return out, bad


def arrays(trio):
    a, b, c = trio
    sites = sorted(a.keys() & b.keys() & c.keys())

    def select(d):
        return np.array([d[k] for k in sites]).T

    x, s, _ = select(pooled(a, b))
    y, t, n = select(c)
    return sites, x, y, s, t, n


def delta(x, y, w=1):
    p = np.sum(w * y, axis=-1, keepdims=True) / np.sum(
        np.ones_like(y) * w, axis=-1, keepdims=True
    )
    return 100 * (
        1 - np.sum(w * (x - y) ** 2, axis=-1) / np.sum(w * (y - p) ** 2, axis=-1)
    )


def stress(trio, labels):
    sites, x, y, _, se, n = arrays(trio)
    keep = np.array([k not in labels for k in sites])
    cols = np.c_[
        np.log(n), [k in ("Breast", "Ovarian", "Prostate", "Cervical") for k in sites]
    ]
    x, y, w = x[keep], y[keep], se[keep] ** -2
    base = heldout(cols[keep], y, 0.1)[0]
    out = {
        "rho": spearman(x, y),
        "sign_agree": int((x * y > 0).sum()),
        "nonzero": int((x * y != 0).sum()),
    }
    for name, u in (("site", 1), ("precision", w)):
        row = {"oracle": delta(x, y, u)}
        for k, p in (
            ("source_mean", np.mean(x) if name == "site" else np.average(x, weights=w)),
            ("zero", 0),
            ("local", base),
        ):
            row[k] = 100 * (1 - np.sum(u * (x - y) ** 2) / np.sum(u * (p - y) ** 2))
        out[name] = row
    return out


def shock(trio, corr):
    sites = arrays(trio)[0]
    z = np.array([[d[k][:2] for k in sites] for d in trio])
    rng = np.random.default_rng(453)
    e = np.sqrt(corr) * rng.normal(size=(10000, 1, len(sites))) + np.sqrt(
        1 - corr
    ) * rng.normal(size=(10000, 3, len(sites)))
    a = z[:, :, 0] + e * z[:, :, 1]
    w = z[:2, :, 1] ** -2
    x = (a[:, :2] * w).sum(axis=1) / w.sum(axis=0)
    return np.quantile(delta(x, a[:, 2]), [0.025, 0.5, 0.975]).tolist()


def run(folder, download=False):
    if sha256((HERE / "STRESS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    root = verify(folder, download, INPUTS)
    p = root / "lee.xml"
    trio = (read(p, "tbl1", 2, 1), read(p, "tbl1", 5, 4), read(p, "tbl3", 2, 1))
    profiles, bad = alternatives(p, trio)
    sites, x, y, _, se, _ = arrays(trio)
    results = {}
    for k, src in profiles.items():
        for label, dest in profiles.items():
            results[k + " to " + label] = stress([src[0], src[1], dest[2]], [])
    docs = ElementTree.parse(root / "samavat.xml")
    text = " ".join("".join(n.itertext()) for n in docs.findall(".//body//p"))
    match = re.search(
        r"pancreatic cancer \(HR per 1-SD increase = (\d\.\d+), 95% CI: (\d\.\d+)–(\d\.\d+)\)",
        text,
    )
    if not match:
        raise ValueError("Singapore report changed")
    return {
        "plan": PLAN,
        "profile": {k: [u, v, t] for k, u, v, t in zip(sites, x, y, se, strict=True)},
        "reflected": bad,
        "omitted_in_Egger_sources": ["Lung"],
        "methods": results,
        "permutations": count_errors(x, y),
        "worst": sites[np.argmax(abs(x - y))],
        "independent": shock(trio, 0.0),
        "shared": shock(trio, 0.5),
        "omissions": {
            "+".join(keys): stress(trio, keys)
            for j in (1, 2)
            for keys in combinations(sites, j)
        },
        "pancreas": {
            "Singapore_HR": list(map(float, match.groups())),
            "Japan_OR": np.exp(y[sites.index("Pancreatic")]),
            "Korea_OR": np.exp(x[sites.index("Pancreatic")]),
        },
    }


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
    path = HERE / "stress.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Sensitivity mismatch")
        print("Sensitivity results match.")
    else:
        path.write_text(text)
