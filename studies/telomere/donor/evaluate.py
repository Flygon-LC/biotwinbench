"""Rebuild the prespecified transfer tests and exploratory timing check."""

import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_donor as m

from . import audit
from .sources import load


def fmt(a):
    return np.asarray(a).round(8).tolist()


def score(panel, year):
    values, n, w = m.evaluate(panel, year)
    src, dst, pool = [x[:, 0] for x in values]
    point = m.risks(src, dst, pool, n, w)
    result = {
        "curves": [fmt(x) for x in values],
        "at_risk": [[counts[int(year)] for _, _, counts in g] for g in panel],
        "points": {k: fmt(v) for k, v in point.items()},
    }
    rng = np.random.default_rng(28002)

    def sample(x):
        # Work on survival scale and cap boundaries. Normal approximation only.
        return np.clip(rng.normal(x[:, 0], x[:, 1], size=(50000, len(x))), 0, 1)

    test = sample(values[1])
    for name, train, pooled in [
        ("fixed", src, pool),
        ("joint", sample(values[0]), pool),
    ]:
        scores = m.risks(train, test, pooled, n, w)
        result[name] = {
            k: fmt(np.percentile(v, [2.5, 97.5]))
            for k, v in scores.items()
            if k not in ("older_pooled", "pooled_brier") or name == "fixed"
        }
    sd = m.worst_pool(*values, w)
    result["overlap_sensitivity"] = fmt(
        point["older_pooled"] + np.array([-1, 1]) * 1.96 * sd
    )
    perturbed = []
    for da in [-7, 0, 7]:
        for db in [-7, 0, 7]:
            a, _, _ = m.evaluate(panel, year + da / 365.25)
            b, _, _ = m.evaluate(panel, year + db / 365.25)
            perturbed.append(m.risks(a[0][:, 0], b[1][:, 0], a[2][:, 0], n, w))
    result["week"] = {
        k: fmt([min(d[k] for d in perturbed), max(d[k] for d in perturbed)])
        for k in ["age", "best_age", "older_pooled"]
    }
    bounds, gains = m.censor_stress(panel, year)
    result["sensitivity"] = {
        "counts": bounds,
        "all_gains": fmt(gains),
        "min": fmt(gains.min()),
        "max": fmt(gains.max()),
    }
    result["audit"] = audit.check(panel, year, result)
    result["mix"] = audit.shifted_check(panel, year, result)
    for low, high in result["audit"]["events"]:
        if low != high:
            raise ValueError("Unresolved event count")
    result["drop_only_outer"] = [m.completion_bounds(c, year) for c in panel[1][:2]]
    return result


def timing(panel):
    out = []
    for month in range(1, 25):
        values, n, w = m.evaluate(panel, month / 12)
        a, b, c = [v[:, 0] for v in values]
        gain = m.risks(a, b, c, n, w)
        out.append(
            {
                "month": month,
                "discovery": fmt(a),
                "replication": fmt(b),
                **{k: fmt(gain[k]) for k in ["age", "best_age", "older_pooled"]},
            }
        )
    return out


def external(hr):
    ratios = np.array(hr)
    beta = np.log(ratios[:, 0])
    se = np.log(ratios[:, 2] / ratios[:, 1]) / 3.92
    test = beta[2:]
    weights = 1 / se[2:] ** 2
    summary = np.average(test, weights=weights)
    half = 1.96 / np.sqrt(weights.sum())
    return {
        "published": hr,
        "validation_fixed_effect": fmt(
            np.exp([summary, summary - half, summary + half])
        ),
        "squared_log_error": {
            k: fmt((test - b) ** 2)
            for k, b in zip(["china", "us", "no_effect"], [*beta[:2], 0], strict=True)
        },
    }


def run(inputs):
    data, hr, adjusted = inputs
    curves, *_ = m.evaluate(data["os"], 2)
    train_gap = 100 * (curves[0][1, 0] - curves[0][0, 0])
    extra = {
        "us_adjusted_death_percent": fmt(adjusted),
        "us_gap_pp": fmt(adjusted[:, 1] - adjusted[:, 0]),
        "china_older_gap_pp": fmt(train_gap),
    }
    return {
        **{
            k: {"one": score(v, 1), "two": score(v, 2), "timing": timing(v)}
            for k, v in data.items()
        },
        "external": external(hr),
        "context": extra,
    }


if __name__ == "__main__":
    import sys

    Path(__file__).with_name("results.json").write_text(
        json.dumps(run(load(Path(sys.argv[1]))), indent=2, allow_nan=False) + "\n"
    )
