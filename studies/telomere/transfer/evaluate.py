"""External checks on relative change, with nested forecasts separated from exploratory fits."""

import numpy as np

from biotwinbench.simulators.telomere_dynamics import fit, weights
from biotwinbench.simulators.telomere_transfer import RelativeForecast

from ..sources import checked, sturm
from . import data


def windows(rows):
    if (
        not np.isfinite(rows).all()
        or any(p != int(p) for p in rows[:, 0])
        or np.any(np.diff(rows[:, 0]) <= 0)
    ):
        raise ValueError("Expected finite ordered measurements")
    by_passage = {int(a[0]): a for a in rows}
    for p, b in by_passage.items():
        if p - 2 in by_passage and p + 2 in by_passage:
            yield by_passage[p - 2], b, by_passage[p + 2]


def summary(errors):
    out = {}
    for name, by_line in errors.items():
        mse = {k: np.mean(np.square(v)) for k, v in by_line.items()}
        out[name] = {
            "mse": np.mean(list(mse.values())),
            "by_line": mse,
            "first": np.mean([v[0] ** 2 for v in by_line.values()]),
            "n": sum(len(v) for v in by_line.values()),
        }
    return out


def transfer(model, lines, reverse=False, has_growth=True):
    errors = {}
    cols = [0, 2, 1] if reverse else [0, 1, 2] if has_growth else [0, 1]
    for line, series in lines.items():
        for a, b, c in windows(series):
            pred = model.log_changes([a[cols], b[cols]], 2)
            observed = np.log(c[cols[1]] / b[cols[1]])
            for k, v in pred.items():
                errors.setdefault(k, {}).setdefault(line, []).append(v - observed)
    return summary(errors)


def panel_refit(lines, mutations):
    """One common ridge penalty, with no calibration or tuning on held-out lines."""
    inputs, groups, y = [], [], []
    for line, series in lines.items():
        for a, b, c in windows(series):
            change = np.log(b[1] / a[1])
            inputs.append(
                [
                    b[0],
                    change,
                    *(
                        [np.log(b[2] / a[2]), *(b[3:] - a[3:])]
                        if mutations
                        else b[2:] - a[2:]
                    ),
                ]
            )
            y.append(np.log(c[1] / b[1]))
            groups.append((line, 0))
    inputs = np.array(inputs)
    y = np.array(y)
    methods = {"local": [0, 1]}
    methods.update(
        {"growth": [0, 1, 2], "mutations": [0, 1, 3, 4], "all": list(range(5))}
        if mutations
        else {
            "senescence": [0, 1, 2, 3, 4],
            "damage": [0, 1, 5, 6],
            "all": list(range(7)),
        }
    )
    errors = {}
    for line in lines:
        test = np.array([g[0] == line for g in groups])
        w = weights([g for g in groups if g[0] != line])
        for k, idx in methods.items():
            x = inputs[:, idx]
            rule = fit(x[~test], y[~test, None], w, 1.0)
            errors.setdefault(k, {})[line] = rule(x[test])[:, 0] - y[test]
    return summary(errors)


def run(folder, download=False):
    checked(folder, download)
    source = sturm(folder)
    model = RelativeForecast.fit(source)
    reverse = RelativeForecast.fit(source, reverse=True)
    cache = folder / "next"
    data.check(cache, download)
    cohorts = data.observations(cache)
    primary = {
        k: transfer(model, v, has_growth=k != "Ardana") for k, v in cohorts.items()
    }
    secondary = {
        k: transfer(reverse, v, reverse=True)
        for k, v in cohorts.items()
        if k != "Ardana"
    }
    return {
        "telomere": primary,
        "growth": secondary,
        "within": {
            "Kim17": panel_refit(cohorts["Kim17"], True),
            "Ardana": panel_refit(cohorts["Ardana"], False),
        },
        "weighted": transfer(model, data.legzdina(lambda y, limit: np.array(y), True)),
    }
