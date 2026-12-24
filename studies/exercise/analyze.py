"""Local rebuild of two temporal holdouts and paired uncertainty estimates."""

import json
import sys

import numpy as np

from physiology import develop, errors, forecast, load, products, prompt
from replay import controls, entries, read
from round_rules import COUNT, ROOT

REPS = 4000


def clusters(e, group, rng):
    """Resample whole PSUs within strata, with the same draw across all endpoints."""
    ids, g = np.unique(group, axis=0, return_inverse=True)
    sizes = np.bincount(g)
    sums = np.array([products(e[g == i]) * s for i, s in enumerate(sizes)])
    count = np.zeros((REPS, len(ids)))
    for label in np.unique(ids[:, 0]):
        idx = np.where(ids[:, 0] == label)[0]
        count[:, idx] = rng.multinomial(
            len(idx), np.ones(len(idx)) / len(idx), size=REPS
        )
    moments = (count @ sums.reshape(len(ids), -1)) / (count @ sizes)[:, None]
    return moments.reshape(REPS, *sums.shape[1:])


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def reduced(covs, weights):
    w = np.asarray(weights, dtype=float)
    w /= w.sum(axis=1, keepdims=True)
    mse = np.einsum("bcthij,ti,tj->bcth", covs[..., :4, :4], w, w)
    return (100 / (1 + mse / covs[..., 0, 0])).mean(axis=(1, 2, 3))


def intervals(covs, valid, rng):
    base = reduced(covs, controls()["stack"])
    models = {}
    for model, weights in valid:
        diffs = np.stack([reduced(covs, w) - base for w in weights], axis=1)
        draws = rng.integers(0, COUNT, (REPS, COUNT))
        models[model["id"]] = interval(np.take_along_axis(diffs, draws, axis=1).mean(1))
    out = {"models": models}
    for name, a, b in [("ridge", 0, 1), ("trees", 4, 2)]:
        rel = 1 - covs[..., b, b] / covs[..., a, a]
        means = rel.reshape(REPS, 4, 6).mean(2) * 100
        out[name] = [interval(x) for x in means.T]
    return out


def verify_values(a, b):
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError("keys differ")
        for k in a:
            verify_values(a[k], b[k])
    elif isinstance(a, list) and isinstance(a[0], dict):
        for x, y in zip(a, b, strict=True):
            verify_values(x, y)
    elif isinstance(a, str):
        if a != b:
            raise ValueError("source digest mismatch")
    else:
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-9)


def analyze(path):
    valid, _ = entries(read("roster.json"), read("sealed.json"))
    rng = np.random.default_rng(20261224)
    train, info = load(path, 1999)
    cv, stack = develop(train)
    verify_values(
        {"cov": cv.tolist(), "source": info, "stack": stack}, read("development.json")
    )
    if prompt(cv, len(train[0])) != (ROOT / "prompt.txt").read_text():
        raise ValueError("prompt mismatch")
    study = []
    draws = []
    for year in (2001, 2003):
        test, meta = load(path, year)
        fitted = forecast(train, test[:2])
        e = errors(fitted, test[2])
        cov = products(e)
        study.append(
            {
                "cycle": year,
                "source": meta,
                "cov": cov.tolist(),
                "rmse": np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1)).tolist(),
            }
        )
        draws.append(clusters(e, test[3], rng))
    return {
        "holdout.json": study,
        "intervals.json": intervals(np.stack(draws, axis=1), valid, rng),
    }


if __name__ == "__main__":
    for file, payload in analyze(sys.argv[1]).items():
        if (ROOT / file).exists():
            verify_values(payload, read(file))
            print(file, "verified")
        else:
            with (ROOT / file).open("x") as f:
                json.dump(payload, f, indent=2, allow_nan=False)
                f.write("\n")
