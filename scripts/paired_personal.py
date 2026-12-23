"""Replay paired Individual change comparisons and unranked checks from local inputs."""

import argparse
import math
from itertools import combinations
from pathlib import Path

from biotwinbench.challenge import personal
from biotwinbench.challenge import personal_engine as engine
from biotwinbench.challenge.twin_v2 import serialized
from scripts import build_personal, personal_external

SEED = 20261223
RESAMPLES = 2000


def losses(errors):
    """Raw and centered MSE by model and target. Persistence is model zero."""
    import numpy as np

    # A constant reference can acquire a tiny spurious variance through rounding.
    # The locked scorer requires strictly positive reference errors.
    if (np.ptp(errors[:, 0], axis=0) == 0).any():
        raise ValueError("No variation in reference changes")
    raw = np.mean(errors**2, axis=0)
    centered = np.var(errors, axis=0)
    return np.stack((raw, centered), axis=-1).tolist()


def series(errors, points):
    """First the original sample, then paired draws in the locked panel order."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    parts = {}
    for key in engine.WEIGHTS:
        residuals = errors[key]
        n = len(residuals)
        panel = []
        for i in range(RESAMPLES + 1):
            sample = residuals if i == 0 else residuals[rng.integers(n, size=n)]
            pairs = losses(sample)
            panel.append([engine.summarize(p, pairs[0])["score"] for p in pairs])
        parts[key] = np.array(panel)

    result = {}
    for j, (name, point) in enumerate(points.items()):
        scores = np.array(
            [
                engine.weighted({k: v[i, j] for k, v in parts.items()})
                for i in range(RESAMPLES + 1)
            ]
        )
        # Released moments are rounded to 12 places. Report the official point.
        if abs(scores[0] - point) > 1.01e-6:
            raise ValueError(f"Direct and aggregate scores disagree for {name}")
        scores[0] = point
        result[name] = scores
    return result


def comparison(first, second):
    import numpy as np

    gains = first - second
    lower, upper = np.percentile(gains[1:], [2.5, 97.5], method="linear")
    # With 2,000 six-place gains, linear interpolation can need nine places.
    return {
        "delta": round(float(gains[0]), 6),
        "lower": round(float(lower), 9),
        "upper": round(float(upper), 9),
    }


def intervals(panel, rules, coefficients, residuals):
    """The interval center is the submitted prediction including any shift."""
    import numpy as np

    out = {}
    for j, name in enumerate(panel["targets"]):
        train_mse = engine.mse(panel["moment"], coefficients[j])
        radius = rules[j]["width"] * math.sqrt(train_mse)
        out[name] = {
            "coverage": round(float(np.mean(np.abs(residuals[:, j]) <= radius)), 6),
            "mean_width": round(2 * radius * panel["units"][j], 6),
        }
    return out


def trial(panel, rows, forecasts):
    """Supplement group change minus observed placebo group change, in source units."""
    import numpy as np

    start = 1 + len(panel["features"])
    placebo = np.asarray(panel["moment"][0][start:])

    def difference(means):
        values = (means - placebo) * panel["units"]
        return dict(zip(panel["targets"], values.round(6).tolist(), strict=True))

    inputs = rows[:, :start].mean(axis=0)
    return {
        "observed": difference(rows[:, start:].mean(axis=0)),
        "predicted": {
            name: difference(np.asarray(maps)[:, :start] @ inputs)
            for name, maps in forecasts.items()
        },
    }


def simulator(panel, rows, projected):
    """Compare both raw physical projections and zero change on the kg scale."""
    import numpy as np

    observed = rows[:, 1 + len(panel["features"]) :] * panel["units"]
    forecasts = {"reference": np.zeros_like(observed), **projected}
    forecasts = np.asarray(list(forecasts.values()))
    pairs = losses(forecasts.transpose(1, 0, 2) - observed[:, None, :])
    return {
        mode: engine.summarize(p, pairs[0])
        | {
            "rmse": [round(math.sqrt(raw), 6) for raw, _ in p],
            "mean_change": pred.mean(axis=0).round(6).tolist(),
        }
        for mode, p, pred in zip(
            ("reference", *projected), pairs, forecasts, strict=True
        )
    }


def external(panel, pairs, policies):
    """Transport a fixed age and grip rule without learning from Printes."""
    import numpy as np

    j = panel["targets"].index("12wk:grip")
    age, grip, later = np.asarray(pairs).T
    observed = later - grip
    models = {}
    for name, (answer, mode) in policies.items():
        rules = [dict(rule, shift=0.0) for rule in answer["models"]["trial"]]
        fitted = engine.fit(
            panel, rules, "reference" if mode == "reference" else "grip"
        )
        row = fitted[j]
        prediction = np.full(len(grip), row[0], dtype=float)
        for label, values in (("demo:age", age), ("level:grip", grip)):
            i = panel["features"].index(label)
            z = (values - panel["center"][i]) / panel["scale"][i]
            prediction += z * row[i + 1]
        prediction *= panel["units"][j]
        error = prediction - observed
        models[name] = {
            "mean_change": round(float(prediction.mean()), 6),
            "rmse": round(math.sqrt(np.mean(error**2)), 6),
            "mae": round(float(np.abs(error).mean()), 6),
        }
    return {
        "n": len(grip),
        "observed_mean": round(float(observed.mean()), 6),
        "models": models,
    }


def report(packet, target, rows, projected, pairs, policies, entrants):
    import numpy as np

    fits = {"reference": policies["reference"], **policies}
    for name in entrants:
        for mode in ("local", "restricted"):
            fits[name, mode] = (policies[name][0], mode)
    points = {
        name: engine.evaluate(packet, answer, target, mode)["score"]
        for name, (answer, mode) in fits.items()
    }
    errors = {}
    coverage = {name: {} for name in entrants}
    for key, panel in packet["panels"].items():
        data = np.asarray(rows[key])
        if len(data) != panel["test"]:
            raise ValueError("Unexpected held-out count")
        maps = {
            name: engine.fit(panel, answer["models"][key], mode)
            for name, (answer, mode) in fits.items()
        }
        # Keep participant, model and target axes together for every draw.
        errors[key] = np.einsum("ij,mtj->imt", data, list(maps.values()))
        for j, name in enumerate(maps):
            if name in coverage:
                rules = policies[name][0]["models"][key]
                coverage[name][key] = intervals(
                    panel, rules, maps[name], errors[key][:, j]
                )
        if key == "trial":
            groups = trial(panel, data, {k: maps[k] for k in policies})

    scores = series(errors, points)
    paired = {
        name: {
            "local": comparison(scores[name], scores[name, "local"]),
            "restricted": comparison(scores[name], scores[name, "restricted"]),
            "ridge": comparison(scores[name], scores["ridge"]),
        }
        for name in entrants
    }
    return {
        "packet_id": packet["packet_id"],
        "seed": SEED,
        "resamples": RESAMPLES,
        "method": (
            "Individual points, full minus comparator. Draw participants within each "
            "panel, jointly for all models and targets. Recompute raw and centered "
            "persistence errors each time. Linear 2.5th and 97.5th percentiles "
            "condition on fixed development data and fits, without multiplicity "
            "adjustment. Both own-policy refits (local and restricted) must have "
            "positive lower endpoints to pass. Pairwise gaps are first minus second."
        ),
        "paired": paired,
        "passes": {
            name: all(row[mode]["lower"] > 0 for mode in ("local", "restricted"))
            for name, row in paired.items()
        },
        "reference": {k: comparison(scores[k], scores["reference"]) for k in entrants},
        "pairwise": [
            {"first": a, "second": b, **comparison(scores[a], scores[b])}
            for a, b in combinations(entrants, 2)
        ],
        "intervals": coverage,
        "trial": groups,
        "external": external(
            packet["panels"]["trial"],
            pairs,
            {k: policies[k] for k in (*entrants, "ridge", "reference")},
        ),
        "simulator": simulator(
            packet["panels"]["physical"], np.asarray(rows["physical"]), projected
        ),
        "drift": engine.evaluate(packet, engine.starter(packet), target, "drift"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = personal.default_root()
    packet, manifest, target, _ = personal.verify(root)
    policies = personal.programs(root, packet, manifest)
    entrants = sorted(k for k, v in manifest["files"].items() if v is not None)
    rebuilt, held, rows, projected = build_personal.build(args.folder)
    if rebuilt != packet or held != target:
        raise ValueError("Rebuilt sources disagree with the frozen summaries")
    pairs = personal_external.load(args.folder)
    raw = serialized(report(packet, target, rows, projected, pairs, policies, entrants))
    path = root / "paired.json"
    if path.is_symlink():
        raise ValueError("Unexpected link at paired.json")
    if args.check:
        if not path.is_file() or path.read_bytes() != raw:
            raise SystemExit("Paired summary mismatch")
        print("Paired summary matches")
    else:
        path.write_bytes(raw)


if __name__ == "__main__":
    main()
