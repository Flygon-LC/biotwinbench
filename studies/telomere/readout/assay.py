"""Cross-study prediction. Refit inside each draw and exclusion."""

from itertools import combinations

import numpy as np

from biotwinbench.simulators.telomere_readout import transport


def gain(a, b):
    return 100 * (1 - a / b)


def limits(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def ratios(error, w):
    return gain((error["assay"] * w).sum(-1), (error["history"] * w).sum(-1))


def primary(d):
    rng = np.random.default_rng(277)
    f = np.array([v.trf for v in d])
    n = len(d)
    b, e = transport(d, extended=True)
    pop = np.array([v.n for v in d])
    labels = np.zeros((2380, n), bool)
    for i, c in enumerate(combinations(range(n), 4)):
        labels[i, list(c)] = True
    null = ratios(transport(d, labels=labels)[1], np.ones(n))
    ids = np.arange(n)
    count = sum(rng.multinomial(g.sum(), g / g.sum(), size=2000) for g in (f, ~f))
    keep = np.all([(count[:, g] > 0).sum(-1) > 1 for g in (f, ~f)], axis=0)
    count = count[keep]
    _, draws = transport(d, count)
    boot = ratios(draws, count)
    drop = []
    for i in ids:
        reduced = d[:i] + d[i + 1 :]
        drop.append(ratios(transport(reduced)[1], np.ones(n - 1)))
    g = ratios(e, np.ones(n))
    per_method = {key: ratios(e, index) for key, index in [("TRF", f), ("qPCR", ~f)]}
    drift = np.array([v.drift for v in d])
    duration = np.array([v.years for v in d])
    scale = np.array([v.n / (v.n - 1) for v in d])
    # Post-score audit: give the competing models the same rate assumptions.
    pooled = (np.sum(drift / duration) - drift / duration) / (n - 1) * duration
    matched = (f[:, None] == f) & ~np.eye(n, dtype=bool)
    by_class = (matched @ (drift / duration)) / matched.sum(1) * duration
    adjustments = {
        label: {
            key: np.mean(e[key] + scale * ((drift - change) ** 2 - drift**2))
            for key in ("pooled", "class", "history", "assay", "copy")
        }
        for label, change in [("pooled", pooled), ("method", by_class)]
    }
    return {
        "n": int(pop.sum()),
        "k": n,
        "reduction": g,
        "intervals": limits(boot),
        "resamples": len(count),
        "method": per_method,
        "method_interval": {
            name: limits(ratios(draws, count * mask))
            for name, mask in [("TRF", f), ("qPCR", ~f)]
        },
        "class_interval": limits(
            gain((draws["class"] * count).sum(-1), (draws["pooled"] * count).sum(-1))
        ),
        "passed": bool(np.min(limits(boot)) > 0 and min(per_method.values()) > 0),
        "shuffled_at_least": int((null >= g - 1e-10).sum()),
        "shuffled_total": len(null),
        "mean_loss": {k: np.mean(v) for k, v in e.items()},
        "weighted": ratios(e, pop),
        "by_country": ratios(transport(d, country=True)[1], np.ones(n)),
        "posthoc_drift": adjustments,
        "wins": int((e["assay"] < e["history"]).sum()),
        "folds": [
            {
                "name": v.name,
                "n": v.n,
                "method": "TRF" if v.trf else "qPCR",
                "years": v.years,
                "correlation": v.correlation,
                "best": v.slope,
                "study_shift": v.drift,
                "fit": {k: b[k][i] for k in ("assay", "history", "class", "pooled")},
                "loss": {
                    k: e[k][i]
                    for k in ("assay", "history", "class", "pooled", "copy", "shift")
                },
                "omit": drop[i],
            }
            for i, v in enumerate(d)
        ],
    }


def paired(d, x):
    slopes = np.array(
        [np.mean([s.slope for s in d if s.trf == flag]) for flag in (False, True)]
    ).clip(0, 1)
    pooled = np.mean([s.slope for s in d]).clip(0, 1)

    def metrics(x):
        a = x[..., 0, :]
        y = x[..., 1, :]
        z = a - a.mean(-2, keepdims=True)
        den = (z**2).mean(-2)
        best = (y * z).mean(-2) / den
        r = best * np.sqrt(den) / np.std(y, axis=-2)

        def err(b):
            return np.mean(((y - a) + (1 - b[..., None, :]) * z) ** 2, axis=-2) / den

        loss = {
            k: err(np.broadcast_to(b, best.shape))
            for k, b in [
                ("same", slopes),
                ("pooled", pooled),
                ("flip", slopes[::-1]),
                ("copy", 1.0),
                ("best_slope", best),
            ]
        }
        return {
            "best": best,
            "correlation": r,
            "loss": loss,
            "vs_pool": gain(loss["same"], loss["pooled"]),
            "vs_copy": gain(loss["same"], loss["copy"]),
            "change_r": np.corrcoef((y - a).T)[0, 1] if x.ndim == 3 else None,
        }

    out = metrics(x)
    idx = np.random.default_rng(382).integers(len(x), size=(5000, len(x)))
    boot = metrics(x[idx])
    out.update(
        {
            key + "_interval": limits(boot[key])
            for key in ("vs_pool", "vs_copy", "correlation")
        }
    )
    out.update(order=["qPCR", "TRF"], slopes=slopes, pooled=pooled, n=len(x))
    # Benetos et al. 2013, text immediately preceding Fig 1. Positional only.
    r = 0.91
    lsadt = {
        k: 1 + v * v - 2 * r * v
        for k, v in {
            "method": np.mean([v.correlation for v in d if v.trf]),
            "pooled": np.mean([v.correlation for v in d]),
            "copy": 1.0,
            "oracle": r,
        }.items()
    }
    out["LSADT_standardized_loss"] = lsadt
    return out


def calibration(d, x):
    """Supplementary paired baseline calibration. No clinical interpretation."""
    slopes = np.array(
        [np.mean([s.slope for s in d if s.trf == flag]) for flag in (False, True)]
    )
    pooled = np.mean([s.slope for s in d])

    def trial(x):
        first = x[..., 0, :]
        later = x[..., 1, :]
        z = first - first.mean(axis=-2, keepdims=True)
        den = np.mean(z * z, axis=-2)
        r = np.prod(z, axis=-1).mean(-1) / np.prod(den, axis=-1) ** 0.5
        best = np.mean(z * later, axis=-2) / den

        def mse(b):
            return (
                np.mean(
                    (
                        (later - first)
                        + z * (1 - np.broadcast_to(b, best.shape)[..., None, :])
                    )
                    ** 2,
                    axis=-2,
                )
                / den
            )

        loss = {
            k: mse(v)
            for k, v in {
                "plain": slopes,
                "floor": np.maximum(r[..., None] ** 2, slopes),
                "common": r[..., None],
                "copy": 1.0,
                "pooled": pooled,
                "best_lower": np.clip(best, 0, pooled),
            }.items()
        }
        return r, loss

    r, loss = trial(x)
    idx = np.random.default_rng(77).integers(len(x), size=(5000, len(x)))
    _, distribution = trial(x[idx])

    def local(joint):
        values = []
        for i, row in enumerate(x):
            train = np.delete(x, i, 0)
            a, b = train[:, 0, :], train[:, 1, :]
            centered = a - a.mean(0)
            slopes = (
                np.linalg.lstsq(centered, b - b.mean(0), rcond=None)[0]
                if joint
                else (centered * b).sum(0) / (centered**2).sum(0)
            )
            delta = row[0] - a.mean(0)
            values.append(b.mean(0) + (delta @ slopes if joint else delta * slopes))
        return np.mean((values - x[:, 1, :]) ** 2, axis=0) / np.var(x[:, 0, :], axis=0)

    return {
        "baseline_r": r,
        "floor": r * r,
        "loss": {**loss, "local": local(False), "local_joint": local(True)},
        "floor_gain": {
            k: [
                gain(loss["floor"], v),
                limits(gain(distribution["floor"], distribution[k])),
            ]
            for k, v in loss.items()
            if k in ("copy", "plain", "common", "pooled")
        },
    }
