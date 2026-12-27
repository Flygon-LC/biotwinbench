"""Independent numerical routes for the copy contrast and exploratory stress tests."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_tails as m
from studies.telomere.boundary import sources

from . import evaluate as e

CHECKS = "25c089882fefa81cc7cd4142e19d70c001ff50cd348442a3e57b04c9428e496b"


def bottom(a, b):
    grid = np.unique(np.r_[a, b])
    counts = np.array(
        [
            np.bincount(np.searchsorted(grid, x), minlength=len(grid)) / len(x)
            for x in (a, b)
        ]
    )
    cumulative = np.cumsum(counts.sum(axis=0))
    share = np.clip((0.5 - np.r_[0, cumulative[:-1]]) / counts.sum(axis=0), 0, 1)
    return (counts[0] - counts[1]) @ share


def quadratic(a, b):
    # z/(z+A) + z/(z+B) = 1/2. Positive root, avoiding subtraction.
    u, v = (
        (1 + np.quantile(a, 0.75)) ** (1 / 0.35),
        (1 + np.quantile(b, 0.75)) ** (1 / 0.35),
    )
    z = 2 * u * v / (u + v + np.sqrt((u + v) ** 2 + 12 * u * v))
    return z / (z + u) - z / (z + v)


def records(data):
    for a, b, _ in data:
        pairs = []
        for c, k, j in sorted(a):
            if j != 1:
                continue
            vals = [table.get((c, k, h), []) for table in (a, b) for h in (1, 2)]
            if min(map(len, vals)) >= 5:
                pairs.append([v[:, 0] for v in vals])
        if len(pairs) >= 3:
            yield from pairs


def audit(data, panel):
    answers = np.array(
        [[bottom(c, d), bottom(a, b), quadratic(a, b)] for a, b, c, d in records(data)]
    )
    np.testing.assert_allclose(
        answers, np.c_[panel.y, panel.x[:, -2:]], rtol=0, atol=2e-12
    )


def check_fit(train, model):
    x = train.design(model)
    beta, pen = m.fit(train, model)
    w = np.array([1 / np.sum(train.sample == k) for k in train.sample])
    w = w / w.sum()
    scale = np.sqrt(w @ (x * x))
    coeff = np.linalg.lstsq(
        np.vstack([x * np.sqrt(w[:, None]), np.diag(scale * np.sqrt(pen))]),
        np.r_[train.y * np.sqrt(w), np.zeros(x.shape[1])],
        rcond=None,
    )[0]
    np.testing.assert_allclose(coeff, beta, atol=1e-10, rtol=1e-9)


def bands(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def resample(sample, rng, n=2000):
    _, ix, counts = np.unique(sample, return_inverse=True, return_counts=True)
    r = len(counts)
    draws = rng.multinomial(r, np.full(r, 1 / r), size=n)
    return np.vstack([np.ones(r), draws])[:, ix] / (r * counts[ix])


def many(x, y, weights):
    p = x.shape[1]
    gram = (weights @ (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)).reshape(
        -1, p, p
    )
    scale = np.sqrt(np.diagonal(gram, axis1=1, axis2=2))
    scale[scale < 1e-10] = 1
    reg = (
        gram[:, None, :, :]
        + np.array(m.GRID)[None, :, None, None]
        * np.eye(p)
        * scale[:, None, :, None] ** 2
    )
    rhs = weights @ (x * y[:, None])
    return np.linalg.solve(reg, rhs[:, None, :, None])[..., 0]


def many_loss(train, test, w, v, model):
    x = train.design(model)
    z = test.design(model)
    folds = np.unique(train.sample, return_inverse=True)[1] % 5
    losses = np.zeros((len(w), len(m.GRID)))
    for f in range(5):
        valid = folds == f
        weights = w[:, ~valid]
        coef = many(x[~valid], train.y[~valid], weights / weights.sum(1, keepdims=True))
        losses += (((coef @ x[valid].T) - train.y[valid]) ** 2 * w[:, None, valid]).sum(
            -1
        )
    select = np.argmin(losses, axis=1)
    predictions = np.clip(many(x, train.y, w) @ z.T, -0.5, 0.5)
    err = ((predictions - test.y) ** 2 * v[:, None, :]).sum(-1)
    np.testing.assert_allclose(
        predictions[0, select[0]],
        m.predict(test, {model: m.fit(train, model)})[model],
        atol=2e-10,
    )
    return err[np.arange(len(w)), select], err[0]


def refits(train, test):
    rng = np.random.default_rng(50072)
    w, v = resample(train.sample, rng), resample(test.sample, rng)
    losses = {"equal": v @ (test.y**2)}
    fixed = {}
    for key in ["assembly", "mean", "pooled", "linked"]:
        check_fit(train, key)
        losses[key], fixed[key] = many_loss(train, test, w, v, key)
    return {
        "paired": {
            k: [d[0], *bands(d[1:])]
            for k, x in losses.items()
            if k != "linked"
            for d in [e.gain(x, losses["linked"])]
        },
        "common_penalty": e.gain(fixed["pooled"], fixed["linked"]).tolist(),
    }


def thinning(data, panel):
    rng = np.random.default_rng(5036)

    def draw(x):
        # Independent samples of five, without replacement inside each draw.
        indices = np.argpartition(rng.random((1000, len(x))), 4, axis=1)[:, :5]
        return np.sort(x[indices], axis=1)

    results = []
    for a, b, c, d in records(data):
        aa, bb, cc, dd = map(draw, (a, b, c, d))
        # With five observations per copy, a majority of the bottom 2.5
        # observations belongs to the copy with the smaller second observation.
        sign = np.sign(dd[:, 1] - cc[:, 1])
        for i in np.flatnonzero(sign == 0):
            sign[i] = np.sign(np.round(bottom(cc[i], dd[i]), 12))
        results.append(0.5 + 0.5 * sign * np.sign(bb[:, 3] - aa[:, 3]))
    values = 100 * m.weights(panel.sample) @ np.array(results)
    return [values.mean(), *bands(values)]


def directions(train, test, external):
    # Column 11 is the log(1+Q75) contrast. Reuse one-column tuning.
    def only_q75(panel):
        x = panel.x.copy()
        x[:, -1] = x[:, 11]
        return replace(panel, x=x)

    coef = m.fit(only_q75(train), "curve")
    result = {}
    for name, p in [("test", test), ("reference", external)]:
        z = m.predict(only_q75(p), {"curve": coef})["curve"]
        scores = e.scores(
            p,
            p.y,
            {
                "q75_refit": z,
                "mixture_refit": m.predict(p, {"curve": m.fit(train, "curve")})[
                    "curve"
                ],
            },
        )
        preds = {"upper": -p.x[:, 11], "mean": -p.x[:, 6], "empirical": p.x[:, 13]}
        if name == "test":
            preds["assembly"] = -p.x[:, 5]
        splits = {}
        for group, valid in {
            "all": np.ones(len(p.y), bool),
            "large": abs(p.x[:, 11]) >= np.log(2),
            "small": abs(p.x[:, 11]) < np.log(2),
        }.items():
            if not valid.any():
                continue
            g = p.sample[valid]
            w = resample(g, np.random.default_rng(5060), 9999)
            subset = {}
            for k, x in preds.items():
                hit = 0.5 + 0.5 * np.sign(
                    np.round(p.y[valid], 11) * np.round(x[valid], 11)
                )
                avg = 100 * w @ hit
                subset[k] = [avg[0], *bands(avg[1:])] if name == "test" else [avg[0]]
            splits[group] = {
                "samples": len(set(g)),
                "pairs": len(g),
                "directions": subset,
            }
        result[name] = {"split": splits, "scores": scores}
    return result


def run(data, external):
    e.check_plan()
    if sha256((e.HERE / "CHECKS.md").read_bytes()).hexdigest() != CHECKS:
        raise ValueError("Checks changed")
    groups = [data["nanopore"], data["fiber"], external]
    train, test, ref = panels = [m.make(items, False) for items in groups]
    for raw, panel in zip(groups, panels, strict=True):
        audit(raw, panel)
    result = {
        "plan": CHECKS,
        "refits": refits(train, test),
        "directions": directions(*panels),
        "depth": {
            "test": thinning(data["fiber"], test),
            "reference": thinning(external, ref),
        },
    }
    return json.loads(
        json.dumps(result, allow_nan=False), parse_float=lambda v: round(float(v), 6)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = run(sources.load(args.cache, False), e.reference_data(args.cache, False))
    path = e.HERE / "audit.json"
    text = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if args.save:
        with path.open("x") as f:
            f.write(text)
    if path.read_text() != text:
        raise ValueError("Audit mismatch")
    print(
        "Verified independent tails, mixture integrals, ridge, transfer and thinning."
    )


if __name__ == "__main__":
    main()
