"""Post-scoring transfer stress tests. Keep even the unsuccessful fits."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators import telomere_divisions as m

from .evaluate import rounded
from .sources import load, prepare


def ranked(groups):
    raw = [
        {k: rankdata(x) / len(x) if k.startswith("rna_") else x for k, x in g.x.items()}
        for g in groups
    ]
    return [
        m.Cohort(d, g.time, g.status) for d, g in zip(prepare(raw), groups, strict=True)
    ]


def indices(groups):
    rng = np.random.default_rng(17064)
    yield [np.ones(len(g.time)) for g in groups]
    for _ in range(500):
        yield [
            np.bincount(
                rng.integers(len(g.time), size=len(g.time)), minlength=len(g.time)
            )
            for g in groups
        ]


def summary(x):
    return rounded(
        np.stack([x[0], *np.percentile(x[1:], [2.5, 97.5], axis=0)], axis=-1)
    )


def event(groups):
    adj = ranked(groups)
    cen, off = m.ablate(groups)
    cases = [
        m.design(groups, "add"),
        m.design(groups, "link"),
        cen,
        off,
        m.design(adj, "add"),
        m.design(adj, "link"),
    ]
    out = []
    for counts in indices(groups):
        try:
            w = [g.weights(c) for g, c in zip(groups, counts, strict=True)]
        except ValueError:
            continue
        out.append([m.predict(groups, x, w) for x in cases])
    a, b, c, d, e, f = np.array(out).swapaxes(0, 1)
    return {
        "draws": len(out) - 1,
        **{
            k: summary(m.gain(t, v))
            for k, t, v in [
                ("original", b, a),
                ("within", c, a),
                ("linear_only", d, a),
                ("full_vs_linear", b, d),
                ("ranked", f, e),
            ]
        },
    }


def assay(groups):
    bg = m.BASE + ["cycling", "tcell", "myeloid", "repair"]
    cols = bg + ["shelterin", "polymerase", "tert", "terc"]
    specs = {"base": m.BASE, "background": bg, "add": cols, "link": cols}
    for name in cols[len(bg) :]:
        specs["without_" + name] = [k for k in cols if k != name]
    targets = [g.x["past"] for g in groups]

    def inputs(k):
        if "past" in specs[k]:
            raise ValueError("Target in predictors")
        xs = [np.column_stack([g.x[t] for t in specs[k]]) for g in groups]
        if k == "link":
            products = [g.x["shelterin"] * g.x["polymerase"] for g in groups]
            for i, x in enumerate(products):
                xs[i] = np.column_stack(
                    [xs[i], (x - products[0].mean()) / products[0].std()]
                )
        return xs

    designs = {k: inputs(k) for k in specs}
    out = np.array(
        [
            [m.ridge_assay(x, targets, w) for x in designs.values()]
            for w in indices(groups)
        ]
    )
    scores = dict(zip(specs, out.swapaxes(0, 1), strict=True))
    compares = [("add", "base"), ("add", "background"), ("link", "add")] + [
        ("add", name) for name in specs if name.startswith("without_")
    ]
    return {
        "errors": {k: rounded(v[0]) for k, v in scores.items()},
        "gains": {
            a + " vs " + b: summary(100 * (1 - scores[a] / scores[b]))
            for a, b in compares
        },
    }


def run(data):
    first = data["ffs"]
    return {
        **{k: event(g) for k, g in data.items()},
        "panels": {
            key: [rounded(np.percentile(g.x[key], [5, 50, 95])) for g in first]
            for key in (*m.LINK, "cycling", "past")
        },
        "assay": assay(first),
        "rank_assay": assay(ranked(first)),
    }


if __name__ == "__main__":
    import sys

    Path(__file__).with_name("shift.json").write_text(
        json.dumps(run(load(Path(sys.argv[1]))), allow_nan=False, indent=2) + "\n"
    )
