"""Do measurements in one study predict a different study's age slopes?"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_age_map import fractional, predict, shuffles
from studies.telomere.inheritance.evaluate import clean

from .audit import plotted
from .sources import HERE, JAIN, sources

PLAN = "bafe6a60298817794f7cdc7a4168c3d2df03752a0b16384bbacfdb2bd61c8d73"
PAIRS = [
    ("fractional", k)
    for k in [
        "mean",
        "line",
        "anatomy",
        "anatomy2",
        "anatomy_length",
        "anatomy2_length",
        "coverage",
        "coverage2",
        "coverage_length",
        "coverage2_length",
    ]
] + [(k + "_length", k) for k in ["anatomy", "anatomy2", "coverage", "coverage2"]]


def weights(chrom):
    groups, index = np.unique(chrom, return_inverse=True)
    n = len(groups)
    return np.random.default_rng(6251).multinomial(n, np.ones(n) / n, 10000)[:, index]


def summary(data, source, y, *, deletions):
    chrom = data["chrom"]
    x = data[source]
    anatomy = data["anatomy"]
    coverage = np.column_stack([data[source + "_count"], data["age"][:, 0]])

    def errors(m):
        out = predict(chrom[m], x[m], anatomy[m], coverage[m], y[m])
        return {k: (v - y[m]) ** 2 for k, v in out.items()}

    loss = errors(chrom > 0)
    w = weights(chrom)
    reduced = [errors(chrom != k) for k in np.unique(chrom)] if deletions else []

    def delta(a, b):
        def value(l):
            return 100 * (1 - l[a].mean() / l[b].mean())

        d = {
            "gain": value(loss),
            "range": np.percentile(
                100 * (1 - w @ loss[a] / (w @ loss[b])), [2.5, 97.5]
            ).tolist(),
        }
        if reduced:
            vals = [value(l) for l in reduced]
            d["deletions"] = [min(vals), max(vals)]
        return d

    change = {a + "_vs_" + b: delta(a, b) for a, b in PAIRS}
    alt = shuffles(x, anatomy)
    mse = loss["fractional"].mean()
    random = np.mean((fractional(alt, y, chrom) - y) ** 2, axis=1)
    p = (1 + int(np.sum(random <= mse + 1e-12))) / (len(random) + 1)
    i = np.flatnonzero(np.diff(chrom) == 0)
    rev = x.copy()
    rev[i], rev[i + 1] = x[i + 1], x[i]
    flip = np.mean((fractional(rev, y, chrom) - y) ** 2)
    signed = np.sign((x[i] - x[i + 1]) * (y[i] - y[i + 1]))
    out = {
        "ends": len(chrom),
        "chromosomes": len(set(chrom)),
        "pairs": len(i),
        "correct": np.sum(0.5 + signed / 2),
        "mean": y.mean(),
        "length_correlation": np.corrcoef(x, y)[0, 1],
        "rmse": {k: np.sqrt(t.mean()) for k, t in loss.items()},
        "gain_vs_swapped": 100 * (1 - mse / flip),
        "shuffle_tail": p,
        "changes": change,
    }
    if deletions:

        def improves(k):
            v = change["fractional_vs_" + k]
            return (
                v["gain"] >= 10
                and v["range"][0] > 0
                and v["deletions"][0] > 0
                and change[k + "_length_vs_" + k]["range"][0] > 0
            )

        out["information"] = (
            all(improves(k) for k in ["anatomy", "anatomy2"])
            and p < 0.05
            and flip > mse
        )
        out["coverage"] = all(improves(k) for k in ["coverage", "coverage2"])
        out["advantage"] = out["information"] and all(
            change["fractional_vs_" + k]["range"][0] > 0
            for k in [
                "line",
                "anatomy_length",
                "anatomy2_length",
                "coverage_length",
                "coverage2_length",
            ]
        )
    return out


def correlations(data):
    cols = {
        "external_child": data["child"],
        "independent_rank": data["independent"],
        "aou_slope": -data["age"][:, 5],
        "aou_strength": -data["age"][:, 1],
        "family_strength": -data["source_r"],
    }
    results = {}
    for name, v in cols.items():
        for k, b in cols.items():
            if name == k:
                break
            ok = np.isfinite(v + b)
            results[name + "_and_" + k] = np.corrcoef(v[ok], b[ok])[0, 1]
    return results


def study(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed record")
    d = sources(folder, download)
    adj = -d["age"][:, 5]
    if not np.all(adj > 0) or not np.isfinite(d["independent"]).sum() == 38:
        raise ValueError("Unexpected summary")
    res = {"plan": PLAN, "associations": correlations(d)}
    for label, source, y in [
        ("primary", "child", adj),
        ("parent", "parent", adj),
        ("pre_adjusted", "child", -d["age"][:, 8]),
        ("random_effect", "child", -d["age"][:, 11]),
        ("figure", "child", -plotted(folder / JAIN)[:, 0]),
    ]:
        res[label] = summary(d, source, y, deletions=label == "primary")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "results.json"
    text = (
        json.dumps(
            clean(study(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    if args.check:
        if text != path.read_text():
            raise SystemExit("Age analysis changed")
        print("Age-slope results match.")
    else:
        path.write_text(text)
