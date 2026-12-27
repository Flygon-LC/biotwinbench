"""Separately recalibrated links, plus an illustration using hypothetical matrices."""

from hashlib import sha256
from itertools import combinations

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import KFold

from biotwinbench.simulators.telomere_hematology import conditional

from .evaluate import HERE, bootstrap, ci, gain, main, tidy
from .link import design
from .sources import load


def features(d, adults):
    x = design(d, 4)
    if adults:
        x = x[(x[:, 4] <= 63.4) & (x[:, 3] == 17)][:, [0, 1, 4, 5, 6, 7, 8]]
    return x


def calibrate(x):
    size = x.shape[1] - 4
    values = {}
    weights = bootstrap(np.random.default_rng(717), x, 2000)
    for pair in combinations(range(4), 2):
        tag = "".join("NMGB"[j] for j in pair)
        order = [*pair, *sorted(set(range(4)) - set(pair))]
        z = np.column_stack([x[:, :size], x[:, size:][:, order]])
        loss = {
            k: np.zeros((len(x), 2))
            for k in ["full", "base", "ols", "age", "onlyLast", "secondLast"]
        }
        for train, test in KFold(5, shuffle=True, random_state=149).split(z):
            g = z[train].T @ z[train]
            for k, i in {
                "full": [0, 2, 3],
                "base": [2, 3],
                "ols": [0, 2, 3],
                "age": [],
                "onlyLast": [3],
                "secondLast": [0, 3],
            }.items():
                c = conditional(g, size, i, shrink=0 if k == "ols" else 0.05)
                loss[k][test] = (z[test] @ c) ** 2
        ref = loss["age"].mean(0)

        def check(a, b, standard, loss=loss, ref=ref):
            e, f = [(loss[k] / (ref if standard else 1)).mean(1) for k in (a, b)]
            return [gain(e.mean(), f.mean()), *ci(gain(weights @ e, weights @ f))]

        values[tag] = {
            "scaled": check("full", "base", True),
            "raw": check("full", "base", False),
        }
        if tag == "NM":
            values[tag].update(
                ols=check("full", "ols", False),
                omitG=check("secondLast", "onlyLast", False),
                rmse={k: np.sqrt(v.mean()) for k, v in loss.items()},
            )
    return {"n": len(x), "pairs": values}


def correlations(x):
    a = x[:, [0, 2]]
    z = x[:, 3:]
    r = z - a @ np.linalg.lstsq(a, z, rcond=None)[0]
    return np.corrcoef(rankdata(r, axis=0).T)


def illustrate(sets):
    cov = np.mean([correlations(features(d, True)) for d in sets.values()], axis=0)
    c = 0.95 * cov + 0.05 * np.eye(4)

    def coefficients(link):
        b = np.eye(4)[:, :2].copy()
        for j in (0, 1):
            i = [1 - j, 2, 3] if link else [2, 3]
            b[i, j] = -np.linalg.solve(c[np.ix_(i, i)], c[i, j])
        return b

    full, base = coefficients(True), coefficients(False)
    scenarios = []
    for low, high in [(0.69, 0.85), (0.75, 0.80)]:
        r = np.eye(4)
        r[np.triu_indices(4, 1)] = [low, high, high, high, low, high]
        r += np.triu(r, 1).T
        np.linalg.cholesky(r)
        scenarios.append(
            {
                "low": low,
                "high": high,
                "gain": gain(np.trace(full.T @ r @ full), np.trace(base.T @ r @ base)),
            }
        )
    return {"source": cov, "examples": scenarios}


def run(folder, download):
    sets = load(folder, download)
    out = {
        k: {
            "overall": calibrate(features(v, False)),
            "adult": calibrate(features(v, True)),
        }
        for k, v in sets.items()
    }
    out.update(
        plan=sha256((HERE / "CALIBRATION.md").read_bytes()).hexdigest(),
        illustration=illustrate(sets),
    )
    return tidy(out)


if __name__ == "__main__":
    main(run, "calibration.json")
