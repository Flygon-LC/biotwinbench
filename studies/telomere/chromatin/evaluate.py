"""Evaluate the fixed study design. Export aggregate statistics only."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_chromatin as model

PLAN = "d926c7a13b2fe76d145ddc22d52462b3543a3ef8d5fbf019e0cb782c33ac34d2"
OUTCOMES = ("labels", "interior", "patches")


def group_loss(p, errors, mask):
    _, _i, n = model.groups(p.end[mask])
    _, g, _ = model.groups(p.sample[mask])
    total = np.zeros((g.max() + 1, errors.shape[1]))
    np.add.at(total, g, errors[mask] / n[:, None])
    return total / np.bincount(g, weights=1 / n)[:, None]


def summary(p, preds, comparisons, external=False):
    names = list(preds)
    e = (np.column_stack(list(preds.values())) - p.y[:, None]) ** 2
    keep = np.ones(len(e), bool)
    z = group_loss(p, e, keep)
    mse = z.mean(axis=0)
    chrom = np.unique(p.chromosome)
    leave = np.array([group_loss(p, e, p.chromosome != c).mean(0) for c in chrom])
    rng = np.random.default_rng(719426)
    if external:
        # Draw chromosome clusters, preserving equal end weights within each draw.
        z = np.array([e[p.chromosome == c].mean(0) for c in chrom])
        weights = np.bincount(np.unique(p.chromosome, return_inverse=True)[1])
    else:
        weights = np.ones(len(z))
    boot = rng.multinomial(len(z), np.full(len(z), 1 / len(z)), size=10000) * weights
    losses = boot @ z
    gain = {}
    for test, ctrl in comparisons:
        a, b = names.index(test), names.index(ctrl)
        lo, hi = np.quantile(1 - losses[:, a] / losses[:, b], [0.025, 0.975])
        omit = 1 - leave[:, a] / leave[:, b]
        gain[test + " vs " + ctrl] = {
            "delta": float(1 - mse[a] / mse[b]),
            "interval": [float(lo), float(hi)],
            "improved": int((z[:, a] < z[:, b]).sum()),
            "omit": [float(omit.min()), float(omit.max())],
        }
    return {"rmse": {k: float(np.sqrt(v)) for k, v in zip(names, mse)}, "gain": gain}


def size(p):
    return {
        "samples": len(np.unique(p.sample)),
        "chromosomes": len(np.unique(p.chromosome)),
        "ends": len(np.unique(p.end)),
        "windows": len(p.y),
    }


def test(p):
    comparisons = [
        ("linked", ctrl)
        for ctrl in (
            "zero",
            "technical",
            "composition",
            "global",
            "shifted",
            "reversed",
            "swapped",
        )
    ]
    comparisons += [("local", "zero"), ("local", "whole"), ("augmented", "oracle")]
    return dict(
        **size(p),
        slopes=model.pooled(p),
        **{
            name: summary(p, model.predict(p, d), comparisons)
            for d, name in enumerate(["sample", "both"])
        },
    )


def outside(p, slopes):
    local, whole = p.x[:, 9], p.x[:, 8]
    pred = np.zeros(len(local))
    for j in np.unique(p.chromosome):
        train = p.chromosome != j
        x = local[train]
        pred[~train] = local[~train] * (x @ p.y[train]) / (x @ x)
    forecasts = {
        "local": local * slopes["local"],
        "whole": whole * slopes["whole"],
        "zero": local * 0,
        "refit": pred,
    }
    return dict(
        **size(p),
        **summary(
            p,
            forecasts,
            [
                ("local", "zero"),
                ("local", "whole"),
                ("local", "refit"),
                ("refit", "zero"),
            ],
            True,
        ),
    )


def run(inputs):
    if sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data, hg, ext = inputs
    main = {
        str(n): {k: test(model.pairs(data, n, j)) for j, k in enumerate(OUTCOMES)}
        for n in (5, 8)
    }
    checking = {
        key: {
            str(n): outside(
                model.pairs([(hg, b)], n, external=True), main["5"]["patches"]["slopes"]
            )
            for n in (3, 5)
        }
        for key, b in zip(("primary", "alternative"), ext, strict=True)
    }
    return {"plan": PLAN, "hprc": main, "reference": checking}
