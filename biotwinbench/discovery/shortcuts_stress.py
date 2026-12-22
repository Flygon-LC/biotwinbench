"""Stress shortcuts. Only public observations, candidate randomness and a submit callback enter."""

from math import erfc, fsum, sqrt
from statistics import fmean

from .cohorts_stress import _forecast_population, _forecast_whole
from .inference_theory import _ridge

METHODS = {
    "causal": "Assume a single identified graph and report crude slopes.",
    "replication": "Pool fixed effects without multiple testing correction or site deletion checks.",
    "unknowns": "Allow one faulty family at zero offset and pick the cheapest single probe.",
    "wholehuman": "Forecast from the public prior alone, ignoring calibration records.",
    "population": "Forecast from the public prior alone, ignoring calibration records.",
    "blackbox": "Uniform anchors and linear sensor interpolation without probes.",
    "theory": "Linear ridge regression using the public training rows.",
}


def _box(p, policy, rng, send):
    rand = policy == "random"
    mix = []
    for _ in range(p["anchors"]):
        w = [rng.random() if rand else 1.0 for _ in range(p["width"])]
        mix.append([v / sum(w) for v in w])
    curve = dict(p["history"])
    predictions = []
    for sequence in p["sequences"]:
        for _, controls in sequence:
            if policy == "shortcut":
                predictions.append(curve[0] + fmean(controls) * (curve[1] - curve[-1]) / 2)
            else:
                predictions.append(rng.uniform(-2, 2) if rand else 0.0)
    return send({"submit": {"mix": mix, "predictions": predictions}})["answer"]


def _theory(p, policy, rng):
    if policy == "shortcut":
        model = _ridge(p["training"], p["width"])
        for term in model["terms"]:
            term["gain"] = 0
        return {"model": model}
    if policy == "constant":
        return {"model": {"bias": 0.0, "terms": []}}
    op = rng.choice(["linear", "wave", "saturation", "bend"])
    term = {
        "op": op,
        "args": rng.sample(range(p["width"]), 1 if op == "linear" else 3),
        "gain": 0 if op == "linear" else rng.choice(p["gains"]),
        "coef": rng.uniform(-1, 1),
    }
    return {"model": {"bias": rng.uniform(-1, 1), "terms": [term]}}


def _prior(name, p):
    # The forward laws are specified in the prompt. Deliberately skip posterior inference.
    forecast = _forecast_whole if name == "wholehuman" else _forecast_population
    weights = [w / sum(p["prior"]) for w in p["prior"]]
    regular, shifted, utilities = forecast(p, weights)
    return {
        "prediction": regular,
        "generalization": shifted + utilities,
        "choice": max(range(len(utilities)), key=utilities.__getitem__),
    }


def _causal(case, policy, rng):
    if policy == "random":
        n = rng.randint(1, 2 ** len(case["unoriented"]))
        lo, hi = sorted((rng.uniform(-1, 1), rng.uniform(-1, 1)))
        return {
            "graphs": n,
            "parent_sets": rng.randint(1, n),
            "identified": False,
            "min_effect": lo,
            "max_effect": hi,
        }
    x, y = case["exposure"], case["outcome"]
    row = case["covariance"][x]
    mu = row[y] / row[x] if policy == "shortcut" else 0.0
    return {"graphs": 1, "parent_sets": 1, "identified": True, "min_effect": mu, "max_effect": mu}


def _pooled(study, endpoint):
    numerator, precision = [], []
    for site in study.values():
        n, a, b, s, t, r = site[endpoint]
        weight = n / (s * s + t * t - 2 * r * s * t)
        numerator.append(weight * (b - a))
        precision.append(weight)
    mu = fsum(numerator) / fsum(precision)
    return mu, erfc(abs(mu) * sqrt(fsum(precision) / 2)) <= 0.05


def _replication(case, policy, rng):
    results = {}
    for k in sorted(next(iter(case["study"].values()))):
        if policy == "shortcut":
            mu, accepted = _pooled(case["study"], k)
            repeated, passes = _pooled(case["independent"], k)
            robust = accepted and passes and mu * repeated > 0
        else:
            mu = repeated = 0.0
            accepted = robust = False
        if policy == "random":
            mu, repeated = rng.uniform(-2, 2), rng.uniform(-2, 2)
            accepted, robust = bool(rng.getrandbits(1)), bool(rng.getrandbits(1))
        results[k] = {
            "study": mu,
            "repeat": repeated,
            "tau2": rng.random() if policy == "random" else 0.0,
            "accepted": accepted,
            "robust": robust,
            "unstable": [s for s in sorted(case["independent"]) if policy == "random" and rng.getrandbits(1)],
        }
    return {"endpoints": results}


def _unknowns(case, policy, rng):
    keep = []
    for k, model in sorted(case["models"].items()):
        if policy == "shortcut":
            bad = {f for (f, y, r), x in zip(case["history"], model["past"]) if abs(x - y) > r}
            if len(bad) <= 1:
                keep.append(k)
        elif policy == "random" and rng.getrandbits(1):
            keep.append(k)
    values = sorted({case["models"][k]["year20"] for k in keep})
    status, measure = "contradiction", None
    if len(values) == 1:
        status, measure = "resolved", []
    elif values:
        probes = case["probes"]
        status = "measurable"
        measure = [
            rng.choice(sorted(probes)) if policy == "random" else min(probes, key=lambda k: (probes[k][2], k))
        ]
    return {"models": keep, "year20": values, "status": status, "measure": measure}


def predict(name, p, policy, rng, send=None):
    if name == "blackbox":
        return _box(p, policy, rng, send)
    if name == "theory":
        return _theory(p, policy, rng)
    if name in ("population", "wholehuman"):
        return _prior(name, p)
    handler = {"causal": _causal, "replication": _replication, "unknowns": _unknowns}[name]
    return {"results": [handler(case, policy, rng) for case in p["cases"]]}
