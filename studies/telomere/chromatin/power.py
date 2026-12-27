"""Matched-molecule diagnostic with exact expected error under uniform site removal."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_chromatin as m

from . import distance as d
from .evaluate import group_loss, size

PLAN = "f5d12c43a2b912836735cd1f7dfd1719a3b0b43ca6794a82ffd3dc3e4d99ba77"
MODELS = {k: d.MODELS[k] for k in ("letters", "pairs")}
MODELS["displaced"] = d.BASE + list(range(54, 70))


def variance(p, n, k):
    """Finite population of n binary sites. Retain k sites without replacement."""
    return p * (1 - p) * (n - k) / ((n - 1) * k)


def matched(data):
    inputs = []
    for a, b in data:
        dest = {}
        for key, reads in b.items():
            t = reads.copy()
            valid = np.isfinite(t[:, :, 1])
            t[:, :, 0][~valid] = np.nan
            v = np.full_like(t[:, :, 0], np.nan)
            v[valid] = variance(t[:, :, 0][valid], t[:, :, 8][valid], t[:, :, 9][valid])
            # Average the per-read variances divided by the usable read count.
            sign = 1 if key[2] == 1 else -1
            t[:, :, 2] = sign * v / np.maximum(valid.sum(0), 1)
            t[:, :, 10] = sign * t[:, :, 10] / np.maximum(valid.sum(0), 1)
            dest[key] = t
        inputs.append((a, dest))
    panels = [m.pairs(inputs, target=j) for j in (0, 1, 2, 10)]
    for p in panels[1:]:
        if not np.array_equal(p.x, panels[0].x):
            raise ValueError("Different eligibility")
    return panels


def assess(p, pred, extra):
    errors = np.column_stack(
        [(f - p.y) ** 2 + extra for f in [np.zeros(len(p.y)), *pred.values()]]
    )
    z = group_loss(p, errors, np.ones(len(p.y), bool))
    boot = np.random.default_rng(719426).multinomial(
        len(z), np.ones(len(z)) / len(z), size=10000
    )
    losses = np.vstack([z.mean(0), boot @ z / len(z)])

    def band(r):
        return [float(r[0]), *map(float, np.quantile(r[1:], [0.025, 0.975]))]

    out = {"null_mse": float(losses[0, 0])}
    for j, k in enumerate(pred, 1):
        out[k] = {
            "gain": band(1 - losses[:, j] / losses[:, 0]),
            "saved": band(losses[:, 0] - losses[:, j]),
            "improved": int((z[:, j] < z[:, 0]).sum()),
        }
    for i, name in [(1, "letters"), (3, "displaced")]:
        out["pairs vs " + name] = band(1 - losses[:, 2] / losses[:, i])
    return out


def run(series):
    if sha256(Path(__file__).with_name("POWER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Power plan changed")
    panels = [matched(data) for data, _, _ in series]
    targets = [p[0] for p in panels]
    fits, _ = d.train(targets[0], targets, MODELS)
    core, _ = d.train(panels[0][1], targets, {"refit": MODELS["pairs"]})
    results = []
    for p, q, v, w in panels:

        def forecast(model, name, cols, p=p):
            beta = np.array([model[i, j][name] for i, j in zip(p.sample, p.chromosome)])
            return (p.x[:, cols] * beta).sum(1)

        pred = {key: forecast(fits, key, cols) for key, cols in MODELS.items()}
        refit = forecast(core, "refit", MODELS["pairs"])
        # Difference between the two gains over zero on the same absolute scale.
        # The expected gain under random site removal is identical to using all sites.
        z = group_loss(
            p, (2 * pred["pairs"] * (p.y - q.y))[:, None], np.ones(len(p.y), bool)
        )[:, 0]
        rng = np.random.default_rng(53206)
        boot = rng.choice(z, size=(10000, len(z))).mean(1)
        results.append(
            dict(
                **size(p),
                advantage=[
                    float(z.mean()),
                    *map(float, np.quantile(boot, [0.025, 0.975])),
                ],
                helpful=int((z > 0).sum()),
                circular=assess(p, pred, w.y),
                full=assess(p, pred, 0),
                thin=assess(p, pred, v.y),
                interior=assess(q, dict(**pred, refit=refit), 0),
            )
        )
    return {"plan": PLAN, "results": results}
