"""Cross-study predictions and paired two-sample bootstrap. Research use only."""

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_heldpanel import fit

SINGLES = ("circle", "content")
MODELS = (*SINGLES, "both")
SEED = 18307
DRAWS = 4000


def ranks(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite two-column batch")
    return (rankdata(x, method="average", axis=0) - 0.5) / len(x)


def training(x, calls, ambiguous=None):
    clear = np.isin(calls, ("Negative", "Positive"))
    if ambiguous is None:
        return x[clear], (calls[clear] == "Positive").astype(float)
    return x, np.where(clear, calls == "Positive", ambiguous).astype(float)


def predict(x, y, incoming):
    """No destination outcomes. Both matrices use their own marginal ranks."""
    a, b = ranks(x), ranks(incoming)
    return np.column_stack(
        [
            fit(a[:, cols], y, degree=1, penalty=1.0).predict(b[:, cols])
            for cols in ((0,), (1,), (0, 1))
        ]
    )


def metrics(y, predictions):
    brier = np.mean((predictions - y[:, None]) ** 2, axis=0)
    n = int(y.sum())
    if n in (0, len(y)):
        auc = np.full(predictions.shape[1], np.nan)
    else:
        wins = y @ rankdata(predictions, axis=0) - n * (n + 1) / 2
        auc = wins / (n * (len(y) - n))
    return np.column_stack((brier, auc))


def differences(scores):
    delta = scores[:2, 0] - scores[2, 0]
    return np.column_stack(
        (delta, 100 * delta / scores[:2, 0], scores[2, 1] - scores[:2, 1])
    )


def contrasts(values):
    keys = ("brier_reduction", "percent_reduction", "auc_increase")
    return {
        name: dict(zip(keys, v, strict=True))
        for name, v in zip(SINGLES, values, strict=True)
    }


def summary(x, y, incoming, target, observed=None):
    p = predict(x, y, incoming)
    if observed is not None:
        p = p[observed]
    p = np.column_stack((p, np.full(len(target), y.mean())))
    scores = metrics(target, p)
    models = {
        name: {"brier": brier, "auc": auc, "mean_probability": avg}
        for name, (brier, auc), avg in zip(
            (*MODELS, "training_constant"), scores, p.mean(axis=0), strict=True
        )
    }
    return {
        "training_lines": len(y),
        "training_positive": int(y.sum()),
        "ranked_tumors": len(incoming),
        "observed_tumors": len(target),
        "observed_positive": int(target.sum()),
        "hindsight_min_constant_brier": target.var(),
        "models": models,
        "gains": contrasts(differences(scores)),
    }


def bootstrap(x, y, incoming, target, draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        i = rng.integers(len(y), size=len(y))
        j = rng.integers(len(target), size=len(target))
        if np.ptp(y[i]) == 0:
            continue
        p = predict(x[i], y[i], incoming[j])
        estimates.append(metrics(target[j], p))
    scores = np.asarray(estimates)
    if not len(scores) or not np.isfinite(scores[:, 0, 1]).any():
        raise ValueError("No valid two-class bootstrap samples")
    gains = np.stack([differences(s) for s in scores])

    def intervals(a):
        return np.nanquantile(a, [0.025, 0.975], axis=0).transpose(1, 2, 0).tolist()

    return {
        "seed": seed,
        "draws": draws,
        "skipped_training": draws - len(scores),
        "skipped_auc_only": int(np.isnan(scores[:, 0, 1]).sum()),
        "models": {
            name: {"brier": br, "auc": auc}
            for name, (br, auc) in zip(MODELS, intervals(scores), strict=True)
        },
        "gains": contrasts(intervals(gains)),
    }


def evaluate(x, calls, tumors, observed, target):
    source = training(x, calls)
    test = tumors[observed]
    primary = summary(*source, test, target)
    bounds = bootstrap(*source, test, target)
    checks = {}
    for name in SINGLES:
        gain = primary["gains"][name]
        checks[name] = {
            "margin": bool(gain["percent_reduction"] > 5),
            "lower_positive": bool(bounds["gains"][name]["percent_reduction"][0] > 0),
            "auc_positive": bool(gain["auc_increase"] > 0),
        }
    return {
        "primary": primary,
        "paired_95": bounds,
        "checks": checks,
        "passed": all(all(v.values()) for v in checks.values()),
        "sensitivity": {
            "rank_all_tumors": summary(*source, tumors, target, observed),
            "dim_infrequent_negative": summary(
                *training(x, calls, False), test, target
            ),
            "dim_infrequent_positive": summary(*training(x, calls, True), test, target),
        },
    }
