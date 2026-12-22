"""Temporal transfer and synthetic coupled-trajectory / population challenges.

All latent quantities and answer keys stay server-side. No intervention or
physiology in the simulations is calibrated for use outside the benchmark.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from math import tanh
from random import Random
from statistics import fmean, pstdev

from ..loader import repo_root

SUITES = {
    "wholehuman": "WholeHumanBench",
    "population": "PopulationTwinBench",
    "future": "FutureBioBench",
}
_ORGANS = (
    "cardiac",
    "vascular",
    "renal",
    "neural",
    "pulmonary",
    "hepatic",
    "muscle",
    "immune",
    "skeletal",
    "endocrine",
)
_MARKERS = (
    "sbp_mmhg",
    "dbp_mmhg",
    "pulse_bpm",
    "creatinine_mg_dl",
    "bun_mg_dl",
    "albumin_g_dl",
    "hba1c_pct",
    "rdw_pct",
    "wbc_k_ul",
    "platelets_k_ul",
)


def _round(values):
    return [round(v, 9) for v in values]


def _schema(names, shift, n=0):
    result = {"prediction": list(names), "generalization": list(shift)}
    if n:
        result["choice"] = f"integer 0..{n - 1}, index of highest utility"
    return result


def _record(prediction, shifted, choice=None):
    result = {"prediction": _round(prediction), "generalization": _round(shifted)}
    if choice is not None:
        result["choice"] = choice
    return result


def _best(values):
    return max(range(len(values)), key=values.__getitem__)


def _wholehuman(focus: int, tier: int, rng: Random):
    """Estimate hidden transport and feedback from one-step calibration pairs."""
    n = len(_ORGANS)
    years = (20, 30, 40)[tier]
    ring = rng.sample(range(n), n)
    # Every network has a directed cycle through all ten systems.
    links = []
    for i in range(n):
        prev = ring[ring.index(i) - 1]
        eligible = [j for j in range(n) if j not in (i, prev)]
        links.append([prev, *rng.sample(eligible, 1 + tier)])
    decay = [rng.uniform(0.002, 0.006) for _ in range(n)]
    feedback = [[rng.uniform(0.003, 0.016) / (1 + tier * 0.4) for _ in js] for js in links]
    carry = [rng.uniform(0.004, 0.014) for _ in range(n)]
    families = [[0.85, 1.0]] if not tier else [[0.80, 1.2], [0.90, 1.6], [0.78, 0.85]]
    if tier == 2:
        families += [[0.85, 1.4], [0.88, 0.95], [0.83, 1.8]]
    cutoff, power = rng.choice(families)
    noise = (0.0, 0.00023, 0.00046)[tier]

    def reserve():
        return [round(rng.uniform(0.70, 0.97), 6) for _ in range(n)]

    def step(x, perturb):
        y = []
        for i, parents in enumerate(links):
            incoming = sum(g * max(0.0, cutoff - x[j]) ** power for j, g in zip(parents, feedback[i]))
            raw = x[i] - decay[i] - carry[i] * (1 - x[i]) - incoming + perturb[i]
            y.append(min(1.0, max(0.0, raw)))
        return y

    zero = [0.0] * n
    pairs = []
    for _ in range(18 + 7 * tier):
        x = [round(rng.uniform(0.23, 0.99), 6) for _ in range(n)]
        pairs.append([x, _round(v + rng.gauss(0.0, noise) for v in step(x, zero))])

    for i in range(n):
        for k in rng.sample(range(len(pairs)), 3 * tier):
            pairs[k][1][i] = None  # missing after-measurements, before is observed

    def run(start, event, schedule):
        x = start
        half = years // 2
        for yr in range(years):
            delta = schedule[yr // half]
            if yr in event:
                delta = [a + b for a, b in zip(delta, event[yr])]
            x = step(x, delta)
            if yr == half - 1:
                mid = x
        return mid, x

    start = reserve()
    shifted = reserve()
    shifted[focus] -= 0.12
    events = {}
    for yr in rng.sample(range(2, years - 1), 2 + tier * 2):
        shock = [0.0] * n
        shock[rng.randrange(n)] = -round(rng.uniform(0.04, 0.16), 6)
        events[yr] = shock
    policies = []
    for _ in range(5 + tier * 2):
        # Zero-sum mathematical redistributions, not biological interventions.
        stages = []
        for _ in range(2):
            a, b, c = rng.sample([j for j in range(n) if j != focus], 3)
            delta = [0.0] * n
            gain = rng.randint(2, 7)
            delta[focus], delta[a], delta[b], delta[c] = (gain / 1000, (10 - gain) / 1000, -0.006, -0.004)
            stages.append(delta)
        policies.append(stages)

    def utility(end):
        return 0.25 * end[focus] + 0.55 * min(end) + 0.20 * fmean(end)

    m, end = run(start, {}, [zero, zero])
    shifted_mid, shifted_end = run(shifted, events, [zero, zero])
    utilities = [utility(run(shifted, events, s)[1]) for s in policies]
    labels = [f"{when}_{name}" for when in ("mid", "end") for name in _ORGANS]
    public = {
        "prompt": (
            "Fictional coupled organ reserves. Infer the fixed hidden rates from unforced "
            "one-year [before, after] pairs. Update all systems simultaneously. Subtract "
            "a system-specific constant, a coefficient times its own deficit (1 - reserve), "
            "and a weighted sum of its parents' deficits max(0, cutoff - reserve)^power "
            "with one coefficient per directed edge. Infer the common [cutoff, power] "
            "from candidate_families. Calibration after-values have independent Gaussian "
            "measurement noise with supplied SD. Predict the latent noise-free process. "
            "When parents are undisclosed (null), "
            "infer them from any systems except self. Null after-values are missing. "
            "Then add any shock and redistribution "
            "and clamp each result to [0,1]. Forecast mid and final vectors for the first "
            "start without shocks, and for the shifted start with its shocks, both without "
            "redistribution. Also forecast shifted final utilities under each two-stage plan, "
            "applying its first vector annually in the first half, then its second annually. "
            "Shock years are zero-based, indices follow systems. Utility = 0.25 * final focus "
            "+ 0.55 * minimum final reserve + 0.20 * mean final reserve. Choose the best plan. "
            "Return numbers in schema order. This simulation is not a clinical prediction."
        ),
        "systems": list(_ORGANS),
        "focus": _ORGANS[focus],
        "parents": links if tier == 0 else None,
        "candidate_families": families,
        "measurement_sd": noise,
        "calibration": pairs,
        "years": years,
        "start": start,
        "shifted_start": shifted,
        "shifted_shocks": {str(k): v for k, v in events.items()},
        "plans": policies,
        "schema": _schema(labels, labels + [f"utility_{i}" for i in range(len(policies))], len(policies)),
    }
    # Persistence with no degradation gives no information about competing plans.
    private = {
        "reference": _record(m + end, shifted_mid + shifted_end + utilities, _best(utilities)),
        "baseline": _record(start * 2, shifted * 2 + [utility(shifted)] * len(utilities), 0),
        "scales": {
            "prediction": [0.035] * (2 * n),
            "generalization": [0.035] * (2 * n) + [0.02] * len(utilities),
        },
        "utilities": utilities,
    }
    return public, private


def _quantile(sorted_values, q):
    """Left-continuous inverse CDF for (value, weight) pairs."""
    threshold = q * sum(w for _, w in sorted_values)
    total = 0.0
    for val, weight in sorted_values:
        total += weight
        if total >= threshold - 1e-12 * threshold:
            return val
    return sorted_values[-1][0]


def _population(focus: int, tier: int, rng: Random):
    """Compressed population of exact integer multiplicities, including rare groups."""
    size = (100_000, 500_000, 1_000_000)[tier]
    n = (64, 96, 128)[tier]
    gap = (0.1, 0.22, 0.35)[tier]
    # The structural form stays fixed across environments; markers interact.
    theta = [rng.uniform(-0.65, 0.65) for _ in range(9)]
    theta[1] = rng.uniform(0.5, 0.95)
    theta[2] = rng.uniform(-0.85, -0.45)
    theta[4] = rng.uniform(-0.95, -0.5)
    theta[6] = rng.uniform(0.2, 0.65)
    theta[8] = rng.uniform(-0.6, -0.2)
    forms = ["0"] if not tier else ["tanh(6*(b-.68))*(a-q)", "(a-b)^2*(1+p)"]
    if tier == 2:
        forms += ["tanh(4*(a+b-1))*c", "abs(a-q)*(1+b)"]
    selected = rng.randrange(len(forms))
    elasticity = rng.choice([-1, 1]) * rng.uniform(0.28, 0.62)
    noise = (0.0, 0.013, 0.029)[tier]

    def outcome(row, plan, error=0.0):
        a, b, c, rare = row
        p, q = plan
        features = (1.0, a, b, c, rare, a * b, p * (1.0 - b), q * (rare + c), (p - q) ** 2)
        extra = (
            tanh(6 * (b - 0.68)) * (a - q),
            (a - b) ** 2 * (1 + p),
            tanh(4 * (a + b - 1)) * c,
            abs(a - q) * (1 + b),
        )
        latent = sum(v * t for v, t in zip(features, theta))
        if tier:
            latent += elasticity * extra[selected]
        return 0.5 + 0.5 * tanh(latent + error)

    def sample(shift):
        k = 4 + 2 * tier
        base = [rng.uniform(0.1, 1.9) for _ in range(n - k)]
        rare = [rng.uniform(0.1, 1.9) for _ in range(k)]
        rare_count = size // (20 if shift else 50)
        rows = []
        for group, weights, count in [(0, base, size - rare_count), (1, rare, rare_count)]:
            subtotal = sum(weights)
            freq = [int(count * w / subtotal) for w in weights]
            freq[-1] += count - sum(freq)
            for f in freq:
                a = rng.uniform(0.25, 1.0) - (gap if shift else 0)
                b = rng.uniform(0.0, 0.8) + (gap if shift else 0)
                c = rng.uniform(-1.0, 1.0)
                rows.append([*_round([a, b, c]), group, f])
        return rows

    base, shifted = sample(False), sample(True)
    # Include enough rare support to identify its interaction coefficient.
    training = []
    for row in rng.sample(sample(False), 22 + 6 * tier) + sample(False)[-6:]:
        plan = _round([rng.random(), rng.random()])
        training.append(row[:4] + plan + _round([outcome(row[:4], plan, rng.gauss(0.0, noise))]))
    # Deliberately contaminate a small number of unlabelled calibration responses.
    # A robust fit to the other rows recovers the withheld coefficients.
    for index in rng.sample(range(22), 2 * tier):
        training[index][-1] = round((training[index][-1] + 0.38) % 1, 9)
    rng.shuffle(training)
    budget = round(rng.uniform(0.65, 1.0), 5)
    plans = [[budget * k / 8, budget * (8 - k) / 8] for k in range(9)]
    rng.shuffle(plans)
    q = (0.10, 0.05, 0.01)[tier]
    floor = round(rng.uniform(0.18, 0.42), 6)

    def summarize(rows, plan):
        y = sorted((outcome(row[:4], plan), row[4]) for row in rows)
        sub = [(outcome(row[:4], plan), row[4]) for row in rows if row[3]]
        return [
            sum(v * f for v, f in y) / size,
            _quantile(y, q),
            _quantile(y, 0.5),
            _quantile(y, 1 - q),
            sum(f for v, f in y if v < floor) / size,
            sum(v * f for v, f in sub) / sum(f for _, f in sub),
        ]

    # Different target systems induce different aggregate vs rare-group objectives.
    rare_weight = round(0.20 + 0.04 * focus, 2)
    utility_weights = [round(0.65 - rare_weight, 2), 0.35, 0.0, 0.0, -0.25, rare_weight]

    def utility(stats):
        return sum(a * b for a, b in zip(stats, utility_weights))

    hold = [0.0, 0.0]
    regular, stress = summarize(base, hold), summarize(shifted, hold)
    utilities = [utility(summarize(shifted, p)) for p in plans]
    labels = ["mean", "lower_quantile", "median", "upper_quantile", "below_floor_share", "rare_group_mean"]
    public = {
        "prompt": (
            "Fictional reserve transfer. Infer this world's hidden coefficients from "
            "unweighted calibration rows [a,b,c,rare,p,q,reserve]. The indicated number "
            "of calibration reserves are corrupted, markers are reliable. A reserve is "
            "(1+tanh(linear combination of [1,a,b,c,rare,a*b,p*(1-b),q*(rare+c),"
            "(p-q)^2,extra] plus Gaussian calibration error))/2. Identify the single extra "
            "feature shared across both panels from candidate_features and estimate its "
            "coefficient. Error SD is given on the latent scale inside tanh. Forecast without "
            "error. Both target panels contain exact integer multiplicities "
            "[a,b,c,rare,count]. Forecast the full weighted distribution summaries at "
            "p=q=0 for the regular panel and then the shifted panel. Use weighted left "
            "inverse-CDF quantiles at alpha, 0.5, 1-alpha. The floor comparison is strict. "
            "Also forecast utility under each allocation [p,q] on the shifted panel, then "
            "choose the highest. Utility is the dot product of utility_weights and the "
            "shifted summaries for each plan. Use schema order. No real interventions."
        ),
        "system": _ORGANS[focus],
        "people_per_panel": size,
        "alpha": q,
        "floor": floor,
        "calibration": training,
        "regular": base,
        "shifted": shifted,
        "plans": plans,
        "candidate_features": forms,
        "latent_error_sd": noise,
        "corrupted_calibration_rows": 2 * tier,
        "utility_weights": utility_weights,
        "schema": _schema(labels, labels + [f"utility_{i}" for i in range(len(plans))], len(plans)),
    }
    average = fmean(row[-1] for row in training)
    constant = [average] * 4 + [float(average < floor), average]
    scales = [0.025, 0.035, 0.03, 0.035, 0.03, 0.035]
    private = {
        "reference": _record(regular, stress + utilities, _best(utilities)),
        "baseline": _record(constant, constant + [utility(constant)] * len(plans), 0),
        "scales": {"prediction": scales, "generalization": scales + [0.02] * len(plans)},
        "utilities": utilities,
    }
    return public, private


@lru_cache(maxsize=2)
def _cohort(early: bool):
    """Read only baseline measurements. Never copy IDs or linked follow-up fields."""
    name = "train_2011_2012" if early else "test_2015_2016"
    path = repo_root() / "benchmarks" / "clinical_longitudinal" / "data"
    with (path / f"clin01_nhanes_{name}.tsv").open(encoding="utf-8") as fh:
        return tuple(
            (int(row["age_yr"]), row["sex"], tuple(float(row[m]) for m in _MARKERS))
            for row in csv.DictReader(fh, delimiter="\t")
        )


def _future(focus: int, tier: int, rng: Random):
    """Forecast later sample summaries under two prespecified demographic mixes."""
    # The public stage ends *before* reading any later measurements.
    early = _cohort(True)
    features = [focus] + rng.sample([k for k in range(10) if k != focus], tier)
    center = [fmean(row[2][k] for row in early) for k in features]
    scale = [pstdev(row[2][k] for row in early) for k in features]
    weights = [1.0] + [round(rng.uniform(-1.0, 1.0), 4) for _ in range(tier)]
    threshold = round(rng.uniform(0.3, 1.3), 3)
    alpha = round(rng.uniform(0.72, 0.92), 3)
    boundary = rng.randint(61, 68)

    def stratify(rows):
        cells = [[] for _ in range(4)]
        for age, sex, x in rows:
            z = [(x[j] - c) / s for j, c, s in zip(features, center, scale)]
            score = sum(w * v for w, v in zip(weights, z))
            if tier == 2:
                score += 0.3 * tanh(z[1] * z[2])
            cells[2 * int(age >= boundary) + int(sex == "M")].append(score)
        return cells

    def summarize(cells, mix):
        vals = sorted((v, w / len(cell)) for w, cell in zip(mix, cells) for v in cell)
        n = sum(mix)
        return [
            sum(v * w for v, w in vals) / n,
            _quantile(vals, 0.5),
            _quantile(vals, alpha),
            sum(w for v, w in vals if v > threshold) / n,
        ]

    strata = stratify(early)
    regular = [len(v) for v in strata]
    shifted = [rng.randint(1, 5) for _ in range(4)]
    shifted[rng.randrange(4)] += 20 + 5 * tier
    base = _record(summarize(strata, regular), summarize(strata, shifted))
    labels = ["mean", "median", "alpha_quantile", "fraction_above_threshold"]
    public = {
        "prompt": (
            "Retrospective sample transfer. Forecast the 2015-16 distribution of a "
            "fixed index from 2011-12 data only. Use a weighted mixture of stratum "
            "distributions, each empirical within its cell. Normalize the supplied "
            "relative weights by their sum. The regular mix uses historical counts, "
            "the shifted mix is hypothetical. Use left inverse-CDF quantiles, strict "
            "above-threshold fraction. Return numbers in schema order for each mix. "
            "These are distinct, selected NHANES-derived samples, not individual "
            "follow-up or population estimates. Later values are perturbed. Do not "
            "look up later data. Sampling variation limits achievable accuracy."
        ),
        "source": "BioTwinBench clin01, baseline columns only",
        "historical_cycle": "2011-2012",
        "forecast_cycle": "2015-2016",
        "age_boundary": boundary,
        "groups": ["below_F", "below_M", "at_or_above_F", "at_or_above_M"],
        "alpha": alpha,
        "threshold": threshold,
        "index": {
            "markers": [_MARKERS[j] for j in features],
            "historical_mean": _round(center),
            "historical_sd": _round(scale),
            "coefficients": weights,
            "formula": "weighted sum of historical z-scores"
            + (" + 0.3*tanh(z2*z3) (1-based)" if tier == 2 else ""),
        },
        "regular_mix": regular,
        "shifted_mix": shifted,
        "historical_cells": [
            {"count": len(cell), "summary": _round(summarize([cell], [1])), "sd": round(pstdev(cell), 7)}
            for cell in strata
        ],
        "historical_mixtures": base,
        "schema": _schema(labels, labels),
    }
    later = stratify(_cohort(False))
    scales = [0.15, 0.19, 0.32, 0.065]
    return public, {
        "reference": _record(summarize(later, regular), summarize(later, shifted)),
        "baseline": base,
        "scales": {"prediction": scales, "generalization": scales},
    }


def make(suite: str, index: int, seed: int) -> tuple[dict, dict]:
    """Create one split. Three tiers (ten focal systems/markers each)."""
    if not isinstance(suite, str) or suite not in SUITES or type(index) is not int or not 0 <= index < 30:
        raise ValueError("unknown cohort task")
    if type(seed) is not int:
        raise ValueError("expected integer seed")
    rng = Random(f"cohort-v1/{suite}/{index}/{seed}")
    fn = {"population": _population, "future": _future, "wholehuman": _wholehuman}[suite]
    return fn(index % 10, index // 10, rng)


def evaluate(public: dict, private: dict, answer: dict) -> dict:
    """Bounded skill by axis, with independent normalized allocation regret."""
    if not isinstance(answer, dict):
        raise ValueError("expected an object")
    result = {}
    for name, scales in private["scales"].items():
        values = answer.get(name)
        if not isinstance(values, list) or len(values) != len(scales):
            raise ValueError(f"{name} must be a vector of length {len(scales)}")
        if any(type(x) not in (int, float) or not -1e6 <= x <= 1e6 for x in values):
            raise ValueError(f"invalid number in {name}")
        if "systems" in public and any(not 0 <= x <= 1 for x in values):
            raise ValueError("reserves and utilities must lie in [0,1]")
        if "people_per_panel" in public:
            if any(not 0 <= x <= 1 for x in values[:6]) or not values[1] <= values[2] <= values[3]:
                raise ValueError("invalid population summary or quantile order")
            if any(not -0.25 <= x <= 1 for x in values[6:]):
                raise ValueError("population utilities outside feasible range")
        if "forecast_cycle" in public and (not 0 <= values[3] <= 1 or values[1] > values[2]):
            raise ValueError("invalid historical fraction or quantile order")
        truth = private["reference"][name]
        result[name] = fmean(
            max(0.0, 1 - abs(v - target) / s) for v, target, s in zip(values, truth, scales)
        )
    if "utilities" in private:
        choice = answer.get("choice")
        utilities = private["utilities"]
        if type(choice) is not int or not 0 <= choice < len(utilities):
            raise ValueError("invalid plan index")
        best, worst = max(utilities), min(utilities)
        result["planning"] = (utilities[choice] - worst) / (best - worst) if best > worst else 1.0
    return result
