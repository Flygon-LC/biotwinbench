"""Test the archived Korean pattern against later UK events and US diagnoses."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_population import ranks, spearman
from studies.telomere.populations.evaluate import check, clean

from .sources import SITES, US, panels

HERE = Path(__file__).parent
PLAN = "dbe2b45731b34cd6382e2896fe94fa1712d9f635a9fa9c921566662cc8ec8d1d"


def rank_swap(x, y, z):
    """Exact signed rank contribution contrast, conditional on full panel ranks."""
    n = len(x)
    if n > 14 or not n == len(y) == len(z):
        raise ValueError("Unexpected site panel")

    def normalize(v):
        r = ranks(v)
        if r.std() == 0:
            raise ValueError("Constant effect")
        return (r - r.mean()) / r.std()

    diff = normalize(x) * (normalize(y) - normalize(z)) / n
    signs = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)
    return {
        "difference": diff.sum(),
        "upper": int(np.count_nonzero(signs @ diff >= diff.sum() - 1e-12)),
        "total": 1 << n,
    }


def contrast(panels, names):
    labels = list(SITES)
    v, s, _ = np.array([[panels[k][site] for site in labels] for k in names]).T
    x, y, z = v.T
    out = rank_swap(x, y, z)
    out["leave_one"] = {
        site: spearman(np.delete(x, j), np.delete(y, j))
        - spearman(np.delete(x, j), np.delete(z, j))
        for j, site in enumerate(labels)
    }
    rng = np.random.default_rng(456)
    a, b, c = v.T[:, None, :] + s.T[:, None, :] * rng.normal(
        size=(3, 10000, len(labels))
    )
    out["noise"] = np.quantile(
        spearman(a, b) - spearman(a, c), [0.025, 0.5, 0.975]
    ).tolist()
    return out


def run(folder, download):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data = panels(folder, download)
    shared = {
        k: {s: v for s, v in panel.items() if s in SITES} for k, panel in data.items()
    }
    old = json.loads((HERE.parent / "populations/stress.json").read_text())["profile"]
    for k, (a, b, _) in old.items():
        np.testing.assert_allclose(
            [a, b], [data["Korea"][k][0], data["Japan"][k][0]], atol=1e-9, rtol=0
        )
    anchor = {k: check(shared["Korea"], shared[k]) for k in ["UK", "MR", "Japan", *US]}
    full = {
        k: check(data["Korea"], data[k])
        for k in ["UK", "MR", *US, *["broad_" + key for key in US]]
    }
    cross = {}
    for source, target in [("MR", "UK"), ("UK", "US"), ("US", "UK"), ("MR", "US")]:
        cross[source + " to " + target] = check(shared[source], shared[target])
    specificity = {
        f"{y} vs {z} with {x}": contrast(data, [x, y, z])
        for x, y, z in [
            ("Korea", "MR", "UK"),
            ("Korea", "PGS", "residual"),
            ("US", "UK", "Korea"),
            ("US", "MR", "Korea"),
        ]
    }
    return {
        "plan": PLAN,
        "pass": bool(anchor["UK"]["pass"] and full["US"]["pass"]),
        "common": anchor,
        "full": full,
        "cross": cross,
        "specificity": specificity,
        "profiles": {
            k: {s: list(v) for s, v in data[k].items()}
            for k in ["Korea", "UK", "MR", *US]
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
    path = HERE / "results.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Incidence audit mismatch")
        print("UK incident outcomes and US diagnostic comparisons match.")
    else:
        path.write_text(text)
