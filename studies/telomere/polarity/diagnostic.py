"""Exploratory control after scoring. What if the new sites convey no blood information?"""

import numpy as np

from biotwinbench.simulators.telomere_polarity import (
    block_score,
    forecast,
    panel,
    summarize,
)

from .replay import clean


def run(data):
    train = panel(data["initial"]["data"])
    result = {}
    for name in ("fresh", "screen"):
        m = panel(data[name]["data"])
        y, se = m[:, 5:7].T
        usual = forecast(train, "adeno", m)
        without = m.copy()
        without[:, 4] = 0
        omit = forecast(train, "adeno", without)["combined"]
        c = m[:, 0]
        n = len(np.unique(c))
        draws = np.random.default_rng(241226).integers(n, size=(10000, n))

        def loss(f, y=y, se=se, c=c, draws=draws):
            return block_score((y - f) / se, c, draws)

        full = loss(usual["combined"])
        fixed = loss(omit)
        lung = loss(usual["lung"])
        result[name] = {
            "coefficient_change_only": summarize(100 * (1 - fixed / lung), n),
            "added_blood_with_weights_fixed": summarize(100 * (1 - full / fixed), n),
            "full_vs_half_lung": summarize(
                100 * (1 - full / loss(0.5 * usual["lung"])), n
            ),
            "half_lung_vs_zero": summarize(
                100 * (1 - loss(0.5 * usual["lung"]) / loss(0)), n
            ),
        }
    return clean(result)


def recalibrate(data, external):
    """Learn a global attenuation for each forecast using only the 105-site set."""
    train, cal, test = [panel(data[k]["data"]) for k in ("initial", "fresh", "screen")]
    target = cal[:, 5]
    w = cal[:, 6] ** -2
    factors = {}
    predictions = {}
    base = forecast(train, "adeno", test)
    for key, f in forecast(train, "adeno", cal).items():
        if key == "zero":
            predictions[key] = base[key]
            continue
        factors[key] = float(np.clip(np.sum(w * f * target) / np.sum(w * f**2), 0, 1))
        predictions[key] = base[key] * factors[key]
    out = {"factors": factors}
    where = [
        i for i, r in enumerate(data["screen"]["data"]) if r[0] in external and not r[6]
    ]
    for cohort in ["europe", "taiwan"]:
        if cohort == "europe":
            ids = slice(None)
            y, se = test[:, 5:7].T
        else:
            ids = where
            y, se = np.array([external[data["screen"]["data"][i][0]] for i in where]).T
        c = test[ids, 0]
        n = len(np.unique(c))
        draws = np.random.default_rng(241226).integers(n, size=(10000, n))
        losses = {
            k: block_score((y - f[ids]) / se, c, draws) for k, f in predictions.items()
        }
        losses["original"] = block_score((y - base["combined"][ids]) / se, c, draws)
        out[cohort] = {
            k: summarize(100 * (1 - losses["combined"] / losses[k]), n)
            for k in ("lung", "zero", "original")
        }
    return clean(out)
