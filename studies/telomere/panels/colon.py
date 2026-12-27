"""Three extra colorectal tests with the richer fit held fixed."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from biotwinbench.simulators.telomere_panels import arm_fit, expressed
from studies.telomere.panels import arm, stress
from studies.telomere.panels.evaluate import ROOT, gain
from studies.telomere.panels.sources import digest, expr, series, verify

PLAN = "51781455015122b2d2832e38acf955c34de81aba077ba7877688a47fccfff4bc"
INPUTS = {
    "GSE33113.gz": (
        series("GSE33113"),
        "057da70daadaef4c341cb63b44fb3b8e8d5d3eb937eb132b583086d01cc0e75c",
    ),
    "GSE37892.gz": (
        series("GSE37892"),
        "f602bd75ac96ca235121ca6a19b14e43b2b966056fd6d284d09df9949c619b1a",
    ),
    "GSE14333.gz": (
        series("GSE14333"),
        "f2610b7190b17488a748a522d10ba20b3d8343557d0018a98dd1416ce429f00f",
    ),
}
SIZES = [90, 130, 290]


def read(folder, download):
    root = verify(folder, download, INPUTS)
    genes, train, m = arm.data(root, download, panel_only=True)
    if len(genes) != 6825 or set(genes) & set(arm.TARGETS):
        raise ValueError("panel")
    lookup = arm.platform(root)[0]
    lookup = {i: k for i, k in lookup.items() if k in train}
    with gzip.open(root / "GSE33113.gz", "rt") as f:
        row = next(r for r in f if r.startswith("!Sample_source_name_ch1"))
        use = np.array(
            [s == '"Primary tumor resection"' for s in row.strip().split("\t")[1:]]
        )
        if use.sum() != 90:
            raise ValueError("sample check")
    tests = [
        expr(root / k, lookup, 96, use) if j == 0 else expr(root / k, lookup, SIZES[j])
        for j, k in enumerate(INPUTS)
    ]
    return assemble(genes, train, m, tests, SIZES)


def assemble(genes, train, m, tests, sizes):
    missing = []
    for n, d in zip(sizes, tests, strict=True):
        lost = sorted(set(genes) - set(d))
        if len(lost) > 0.01 * len(genes) or not set(arm.TARGETS) <= set(d):
            raise ValueError(
                f"assay coverage for {n}: {len(lost)} unavailable, targets {set(arm.TARGETS) - set(d)}"
            )
        missing.append(len(lost))
        for k in lost:
            d[k] = np.zeros(n)
    x, y = [expressed(train, names) for names in [genes, arm.TARGETS]]
    z, t = [
        np.vstack([expressed(d, names) for d in tests])
        for names in [genes, arm.TARGETS]
    ]
    group = np.array([m[k] for k in genes])
    ix = [np.where(group == m[k])[0] for k in arm.TARGETS]
    return x, y, z, t, ix, missing


def error(a, y, t, u, pen):
    # Independent reconstruction by explicitly repeating sampled rows.
    mean = y[u].mean()
    m = a[0][np.ix_(u, u)]
    m.flat[:: len(u) + 1] += pen
    pred = mean + a[1][:, u] @ solve(m, y[u] - mean, assume_a="pos")
    return (t - pred) ** 2


def plus(a, b, w):
    return tuple(x + w * y for x, y in zip(a, b, strict=True))


def report(x, y, z, t, ix, missing, names=INPUTS, sizes=SIZES):
    base, blocks = stress.features(x, y, z, ix)
    cfg = json.loads((ROOT / "stress.json").read_text())["array"]["settings"]
    tune = json.loads((ROOT / "arm.json").read_text())["tuning"]
    rich = [plus(base, blocks[j][i], w) for j, ((i, _, w), _) in enumerate(cfg)]
    local = [k[-1] for k in blocks]
    inc = [plus(rich[j], local[j], v) for j, (_, v) in enumerate(cfg)]
    naive, location = [
        np.column_stack(
            [
                (t[:, j] - arm_fit(base, local[j], y[:, j], *c)) ** 2
                for j, c in enumerate(tune[k])
            ]
        )
        for k in ("all", "mix")
    ]

    def pred(u):
        a, b = [], []
        for j, ((_, pen, _), v) in enumerate(cfg):
            args = (y[:, j], t[:, j], u, pen)
            e = error(rich[j], *args)
            a.append(e)
            b.append(error(inc[j], *args) if v else e)
        return np.column_stack(a), np.column_stack(b)

    plain, aug = pred(np.arange(len(y)))
    swaps = np.array(
        [
            [(t[:, j] - arm_fit(rich[j], q, y[:, j], p, v)) ** 2 for q in local]
            for j, ((_, p, _), v) in enumerate(cfg)
        ]
    )
    np.testing.assert_allclose(aug, swaps[np.arange(6), np.arange(6)].T, atol=1e-9)
    splits = np.split(np.arange(len(t)), np.cumsum(sizes)[:-1])
    rng = np.random.default_rng(4663)
    draws = []
    for _ in range(1000):
        a, b = pred(rng.integers(len(y), size=len(y)))
        row = []
        for v in splits:
            s = rng.choice(v, len(v))
            row.append(gain(b[s].mean(), a[s].mean()))
        draws.append(row)
    out = {"plan": PLAN}
    for j, (k, s) in enumerate(zip(names, splits, strict=True)):
        d = {
            "n": len(s),
            "absent": missing[j],
            "swaps": arm.specificity(swaps, s),
            "refits": np.quantile(np.array(draws)[:, j], [0.025, 0.975]).tolist(),
        }
        idx = rng.choice(s, (2000, len(s)))
        for name, u, v in [
            ("increment", aug, plain),
            ("location_vs_all", location, naive),
            ("location_vs_rich", location, plain),
        ]:
            d[name] = {
                "gain": gain(u[s].mean(), v[s].mean()),
                "range": np.quantile(
                    gain(u[idx].mean((1, 2)), v[idx].mean((1, 2))), [0.025, 0.975]
                ).tolist(),
                "others": gain(u[s, 2:].mean(), v[s, 2:].mean()),
            }
        d["mse"] = {
            name: q[s].mean(0).tolist()
            for name, q in [
                ("rich", plain),
                ("added", aug),
                ("location", location),
                ("all", naive),
            ]
        }
        d["pass"] = bool(
            d["swaps"]["pass"]
            and min(
                d["refits"][0], d["increment"]["range"][0], d["increment"]["others"]
            )
            > 0
        )
        out[k[:-3]] = d
    out["pass"] = all(out[k[:-3]]["pass"] for k in names)
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda x: float(f"{float(x):.8g}")
    )


def evaluate(folder, download=False):
    for k, h in [
        ("COLON.md", PLAN),
        (
            "arm.json",
            "3b9fa7215821fbe03452ccaeb8457c9c91793f9b1cb3eaa944d3c15a2849bfd7",
        ),
        (
            "stress.json",
            "e29378e2b83ec3b66e9d49d2ac5788d519f87b2aa78c66fb106393b460a825cc",
        ),
    ]:
        if digest(ROOT / k) != h:
            raise ValueError("settings changed")
    return report(*read(folder, download))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--print", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    r = evaluate(args.folder, args.download)
    if args.print:
        print(json.dumps(r, indent=2))
    elif r != json.loads((ROOT / "colon.json").read_text()):
        raise SystemExit("colorectal comparison mismatch")
    else:
        print("Colorectal tests reproduced.")
