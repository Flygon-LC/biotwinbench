"""Compare dependence models separately from the published classification rules."""

import numpy as np
from scipy.stats import binomtest

from biotwinbench.simulators import telomere_concordance as m


def paired(table, rates):
    n = table.sum()
    cells = table.sum(axis=0)
    wins = int(cells[1, 0, 0] + cells[0, 1, 1])
    losses = int(cells[0, 1, 0] + cells[1, 0, 1])
    scores = {}
    for name, p, stratify in (
        ("external", m.likelihood(rates), False),
        ("refit", None, False),
        ("severity", None, True),
    ):
        scores[name] = [m.brier(table, k, p, stratify) for k in range(2)]
    # Paired nonparametric resampling of counts with fixed external probabilities.
    rng = np.random.default_rng(20261226)
    sample = rng.multinomial(n, cells.ravel() / n, size=20000).reshape(-1, 2, 2, 2)
    prob = m.likelihood(rates)
    y = np.arange(2)
    effect = (prob[0, :, None, None] - y) ** 2 - (prob[1, None, :, None] - y) ** 2
    gain = (sample * effect).sum(axis=(1, 2, 3)) / n
    cases = cells[..., 1].sum()
    return {
        "n": n,
        "cases": cases,
        "table": cells,
        "brier": scores,
        "external_gain_95": np.quantile(gain, [0.025, 0.975]),
        "discordant": [wins, losses],
        "paired_p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        "case_discordance_upper95": 1 - 0.05 ** (1 / cases),
        "label_flips_to_tie": int(np.ceil((wins - losses) / 2)),
        "prior_sweep": {
            str(base): [m.brier(table, k, m.likelihood(rates, base)) for k in range(2)]
            for base in [0.01, 0.1, 0.25]
        },
    }


def evaluate(data, rates, tab, margin):
    counts = tab[:3].sum(axis=-1)
    n = counts.sum(axis=(1, 2))
    p = margin / n[:, None]
    out = {}

    def add(key, prob, **kwargs):
        z = m.loss(prob, counts)
        out[key] = dict(
            loss=z.sum() / n.sum(),
            per_stratum=z / n,
            hits=prob * counts.sum(axis=-1),
            total=(prob * counts.sum(axis=-1)).sum(),
            **kwargs,
        )

    add("independent", np.repeat(m.independent(p[:, 1:])[:, None], 2, axis=1))
    rho, prob = m.refit(p, counts, 17)
    add("refit", prob, rho=rho)
    for name, args in data.items():
        size, r = m.healthy(*args)
        mean = r[np.triu_indices(5, 1)].mean()
        prob, order = m.assess(r, p, counts)
        add(name, prob, n=size, r=r, order=order, rounding=m.rounding(r, p, counts))
        add(name + "_common", m.project(m.exchangeable(mean), p), rho=mean)
        add(name + "_bulk", m.project(m.just_bulk(r), p))
        probe, ordering = m.assess(r, p, counts, 19, 541)
        add(name + "_repeat", probe, order=ordering)
    null = m.no_link_null(margin, n)
    actual = counts[:, :, 1].sum()
    return {
        "marginal": margin,
        "observed": counts[:, :, 1],
        "actual": actual,
        "models": out,
        "independent_null": {
            "reps": len(null),
            "max": null.max(),
            "mean": null.mean(),
            "p": (1 + (null >= actual).sum()) / (len(null) + 1),
        },
        "rules": {
            k: paired(tab[idx], rates)
            for k, idx in {
                "all": slice(None),
                "aa": slice(3),
                "others": slice(3, None),
            }.items()
        },
    }


def followup(data, tab, margin):
    counts = tab[:3].sum(axis=-1)
    p = margin / counts.sum(axis=(1, 2))[:, None]
    out = {"pooled": m.loss(m.pooled(counts), counts).sum() / counts.sum()}
    for name, (bits, seed) in {"main": (17, 29), "check": (18, 541)}.items():
        results = {"common": m.shared(np.eye(5), p, counts, bits, seed)}
        for key, rows in data.items():
            _, r = m.healthy(*rows)
            results[key] = m.shared(r, p, counts, bits, seed, True)
            results[key + "_bulk"] = m.shared(m.just_bulk(r), p, counts, bits, seed)
        out[name] = results
    return out


def tipping(tab, rates):
    """Relabel only bulk-only noncases. No assumptions about individual records."""
    out = []
    table = tab.sum(axis=0, keepdims=True)
    wins = int(table[0, 1, 0, 0])
    losses = int(table[0, 0, 1, 0])
    prob = m.likelihood(rates)
    for i in range(wins + 1):
        out.append(
            {
                "flips": i,
                "bulk": m.brier(table, 0, prob),
                "detail": m.brier(table, 1, prob),
                "paired_p": binomtest(wins - i, wins + losses).pvalue,
            }
        )
        if i < wins:
            table[0, 1, 0] += [-1, 1]
    return out


def run(data, rates, tab, margin):
    import json
    from hashlib import sha256
    from pathlib import Path

    result = evaluate(data, rates, tab, margin)
    result.update(
        shared=followup(data, tab, margin),
        tipping=tipping(tab, rates),
        plans={
            p: sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
            for p in ("PLAN.md", "SHARED.md")
        },
    )
    return json.loads(json.dumps(result, allow_nan=False, default=lambda x: x.tolist()))
