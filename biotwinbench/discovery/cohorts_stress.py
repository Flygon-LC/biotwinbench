"""Optional noisy competing-model cohort problems. Answers are predictive mixtures."""

from __future__ import annotations

from math import exp, fsum, log, tanh
from random import Random
from statistics import fmean

from .cohorts import _ORGANS, _best, _quantile, _record, _schema
from .cohorts import evaluate as evaluate

SUITES = {"wholehuman": "WholeHumanBench", "population": "PopulationTwinBench"}


def _normalize(log_weights):
    peak = max(log_weights)
    mass = [exp(x - peak) for x in log_weights]
    total = fsum(mass)
    return [x / total for x in mass]


def _mix(rows, weights):
    return [fsum(x * w for x, w in zip(col, weights)) for col in zip(*rows)]


def _key(public, weighted, scales):
    a, b, u = weighted
    baseline = _record([0.5] * len(a), [0.5] * (len(b) + len(u)), 0)
    return public, {
        "reference": _record(a, b + u, _best(u)),
        "baseline": baseline,
        "scales": {"prediction": scales, "generalization": scales + [0.018] * len(u)},
        "utilities": u,
    }


def _trajectory(x0, graph, model, shocks, plan, years):
    # The second gate retains the previous deficit as a decaying state.
    parent, delay, cutoff, sensitivity, carry = model
    memory = [0.0] * 10
    states = [x0]
    for t in range(years):
        x = states[-1]
        lag = states[max(0, t - delay)]
        inputs = graph[parent]
        drive = [max(0.0, cutoff - lag[j]) for j in inputs]
        memory = [carry * a + (1 - carry) * b for a, b in zip(memory, drive)]
        pulse = shocks.get(str(t), [0.0] * 10)
        stage = plan[t * 3 // years]
        nxt = []
        for i in range(10):
            m = memory[i]
            loss = 0.006 + 0.008 * (1 - x[i]) + sensitivity * m * m / (0.04 + m * m)
            value = x[i] - loss + pulse[i] + stage[i] * (1 - m)
            nxt.append(max(0.0, min(1.0, value)))
        states.append(nxt)
    return states


def _logsum(scores):
    peak = max(scores)
    return peak + log(fsum(exp(x - peak) for x in scores))


def _whole_weight(pub, model):
    # All measurements in one site share a latent clock and calibration bias.
    ll = 0.0
    for site in pub["sites"]:
        tr = _trajectory(
            site["initial"], pub["graphs"], model, site["shocks"], [[0.0] * 10] * 3, pub["years"]
        )
        terms = []
        for dt in pub["possible_clock_offsets"]:
            for bias in (-pub["offset"], pub["offset"]):
                terms.append(
                    -0.5
                    * fsum(((y - tr[t + dt][i] - bias) / pub["sd"]) ** 2 for t, i, y in site["records"])
                )
        ll += _logsum(terms)
    return ll


def _forecast_whole(pub, weights):
    neutral = [[0.0] * 10] * 3
    a, b, u = [], [], []
    for model in pub["models"]:

        def rollout(start, shocks, plan):
            tr = _trajectory(start, pub["graphs"], model, shocks, plan, pub["years"])
            return tr[pub["years"] // 2] + tr[-1]

        a.append(rollout(pub["regular"], {}, neutral))
        b.append(rollout(pub["shifted"], pub["shocks"], neutral))
        utilities = []
        for plan in pub["plans"]:
            x = rollout(pub["shifted"], pub["shocks"], plan)[10:]
            utilities.append(0.35 * x[pub["focus"]] + 0.35 * min(x) + 0.3 * fmean(x))
        u.append(utilities)
    return _mix(a, weights), _mix(b, weights), _mix(u, weights)


def _wholehuman(focus, tier, rng):
    years = (24, 30, 36)[tier]
    graphs = []
    for _ in range(3 + tier):
        ring = rng.sample(range(10), 10)
        graphs.append([ring[ring.index(i) - 1] for i in range(10)])
    models = [
        [
            i % len(graphs),
            rng.randint(1, 5),
            round(rng.uniform(0.73, 0.90), 4),
            round(rng.uniform(0.013, 0.034), 4),
            round(rng.uniform(0.4, 0.88), 4),
        ]
        for i in range(10 + tier * 4)
    ]
    prior = [rng.randint(1, 9) for _ in models]
    real = rng.choices(models, weights=prior)[0]
    sd, offset = 0.012 + 0.003 * tier, 0.018
    clocks = list(range(-tier, tier + 1))
    sites = []
    neutral = [[0.0] * 10] * 3

    def start():
        return [round(rng.uniform(0.74, 0.95), 5) for _ in range(10)]

    def shocks(count, last):
        events = {}
        for t in rng.sample(range(1, last), count):
            pulse = [0.0] * 10
            pulse[rng.randrange(10)] = -round(rng.uniform(0.09, 0.19), 5)
            events[str(t)] = pulse
        return events

    for _ in range(3):
        x, events = start(), shocks(2, 8)
        tr = _trajectory(x, graphs, real, events, neutral, years)
        bias = rng.choice([-offset, offset])
        dt = rng.choice(clocks)
        rows = [
            [t, i, round(tr[t + dt][i] + bias + rng.gauss(0.0, sd), 7)]
            for t, i in zip(rng.sample(range(2, 13), 8), rng.sample(range(10), 8))
        ]
        sites.append({"initial": x, "shocks": events, "records": rows})
    plans = []
    for _ in range(6 + tier):
        stages = []
        for _ in range(3):
            v = [0.0] * 10
            a, b, c = rng.sample([i for i in range(10) if i != focus], 3)
            v[focus] = rng.randint(2, 10) / 1000
            v[a], v[b], v[c] = 0.013 - v[focus], -0.005, -0.008
            stages.append(v)
        plans.append(stages)
    names = [f"{t}_{name}" for t in ("mid", "end") for name in _ORGANS]
    pub = {
        "prompt": (
            "Infer a posterior over fictional coupled systems. Each candidate "
            "[graph_index,d,cutoff,sensitivity,c] has relative prior weight prior[i]. "
            "One candidate generated all sites. At time t from 0 to years-1, for system i, "
            "parent j=graphs[graph_index][i]. First update m_i (initially 0) to "
            "c*m_i+(1-c)*max(0,cutoff-x[max(0,t-d)][j]). Then update all reserves together: "
            "x[t+1][i]=clip(x[t][i]-.006-.008*(1-x[t][i])-sensitivity*m_i^2/(.04+m_i^2)"
            "+shock[t][i]+plan[floor(3*t/years)][i]*(1-m_i),0,1). Unlisted shocks are zero. "
            "Each site uses zero plan. Records [time,i,value] equal latent x[time+dt][i] "
            "plus bias and independent Gaussian error with given sd. Each site independently "
            "draws ONE shared dt (uniform over possible_clock_offsets) and ONE shared bias "
            "(equiprobable +offset or -offset). The two are independent. Integrate both "
            "out jointly per site. Shock keys are true times without clock error. "
            "Report posterior mean vectors at years/2 and years for regular start without "
            "shocks and shifted start with shocks, both zero plan. Append expected shifted "
            "utility for each three-stage plan, averaging AFTER computing final-state "
            ".35*x[focus]+.35*min(x)+.30*mean(x) per model. Choose the highest expectation. "
            "Return arrays in schema order. All indices zero-based."
        ),
        "systems": list(_ORGANS),
        "focus": focus,
        "years": years,
        "graphs": graphs,
        "models": models,
        "prior": prior,
        "sd": sd,
        "offset": offset,
        "sites": sites,
        "possible_clock_offsets": clocks,
        "regular": start(),
        "shifted": start(),
        "shocks": shocks(6 + tier, years - 3),
        "plans": plans,
        "schema": _schema(names, names + [f"utility_{i}" for i in range(len(plans))], len(plans)),
    }
    weights = _normalize([log(p) + _whole_weight(pub, m) for p, m in zip(prior, models)])
    forecast = _forecast_whole(pub, weights)
    return _key(pub, forecast, [0.024] * 20)


def _reserve(model, row, z, p, q):
    k, h, r, l = model
    a, b, rare = row[:3]
    gate = tanh(k * (a - b + p - h))
    return 0.5 + 0.5 * tanh(
        0.9 * a - 0.75 * b - 0.35 * rare + r * gate + z * (l * q - 0.6 * b) - 0.65 * (q - p) ** 2
    )


def _prevalence(model, row):
    _, h, r, _ = model
    return 0.5 + 0.5 * tanh(2 * (row[1] + 0.5 * row[2] - h - r))


def _pooled_success(model, row):
    a, b, rare, p, q = row[:5]
    prob = _prevalence(model, row)
    return (1 - prob) * _reserve(model, row, 0, p, q) + prob * _reserve(model, row, 1, p, q)


def _distribution(pub, weights, panel, plan):
    # E[subtype response] would erase the tails. Form the full predictive law.
    mass = []
    for model, w in zip(pub["models"], weights):
        for row in panel:
            risk = _prevalence(model, row)
            for z, freq in enumerate((1 - risk, risk)):
                y = _reserve(model, row, z, *plan)
                mass.append((y, w * row[-1] * freq, row[2]))
    mass.sort()
    pairs = [(v, w) for v, w, _ in mass]
    alpha, floor = pub["alpha"], pub["floor"]
    return [
        fsum(v * w for v, w in pairs) / pub["people_per_panel"],
        *[_quantile(pairs, q) for q in (alpha, 0.5, 1 - alpha)],
        fsum(w for v, w in pairs if v < floor) / pub["people_per_panel"],
        fsum(v * w for v, w, g in mass if g) / fsum(w for _, w, g in mass if g),
    ]


def _forecast_population(pub, weights):
    a = _distribution(pub, weights, pub["regular"], [0, 0])
    b = _distribution(pub, weights, pub["shifted"], [0, 0])
    utilities = []
    for plan in pub["plans"]:
        mean, tail, _, _, fail, rare = _distribution(pub, weights, pub["shifted"], plan)
        utilities.append(0.2 * mean + 0.35 * tail + 0.45 * rare - 0.25 * fail)
    return a, b, utilities


def _population(focus, tier, rng):
    size = (100_000, 500_000, 1_000_000)[tier]
    models = [
        [
            rng.randint(2, 9),
            round(rng.uniform(0.1, 0.6), 4),
            round(rng.uniform(0.1, 0.55), 4),
            round(rng.uniform(-0.45, 0.9), 4),
        ]
        for _ in range(10 + 4 * tier)
    ]
    prior = [rng.randint(1, 8) for _ in models]
    real = rng.choices(models, weights=prior)[0]
    training = []
    flip_rates = [0.0, 0.035, 0.12][: tier + 1]
    rates = [rng.choice(flip_rates) for _ in range(2)]
    for i in range(10):
        row = [
            rng.randint(3, 8) / 10,
            rng.randint(2, 7) / 10,
            int(i == 0),
            rng.randint(1, 4) / 10,
            rng.randint(1, 4) / 10,
        ]
        n = 60 - 12 * tier
        prob = _pooled_success(real, row)
        rate = rates[i % 2]
        prob = rate + (1 - 2 * rate) * prob
        training.append(row + [n, sum(rng.random() < prob for _ in range(n))])

    def panel(shift):
        rows = []
        for i in range(24):
            a = rng.uniform(0.28, 0.86) - 0.3 * shift
            b = rng.uniform(0.15, 0.7) + 0.32 * shift
            rows.append([round(a, 5), round(b, 5), int(i < 3)])
        counts = rng.sample(range(1, size), 23)
        edges = [0] + sorted(counts) + [size]
        return [row + [hi - lo] for row, lo, hi in zip(rows, edges, edges[1:])]

    plans = [[i / 8, 1 - i / 8] for i in range(9)]
    rng.shuffle(plans)
    names = ["mean", "lower_quantile", "median", "upper_quantile", "below_floor", "rare_mean"]
    pub = {
        "prompt": (
            "Fictional subtype transfer. One unknown model [k,h,r,l] with relative prior "
            "weights generated the calibration rows [a,b,rare,p,q,n,successes]. Each "
            "trial independently draws binary z with P(z=1)=(1+tanh(2*(b+.5*rare-h-r)))/2. "
            "Reserve y=(1+tanh(.9*a-.75*b-.35*rare+r*tanh(k*(a-b+p-h))"
            "+z*(l*q-.6*b)-.65*(q-p)^2))/2. Trial success is Bernoulli(y). Infer model "
            "posterior via pooled counts. Recorded binary outcomes independently flip "
            "with probability f. Each acquisition batch draws ONE shared f uniformly from "
            "flip_rates, independently of other batches. Even row indices form one batch, "
            "odd row indices the other. Marginalize rates per batch. Panel predictions "
            "are noise-free. For panel rows [a,b,rare,count], "
            "mix both latent z values and ALL candidate models with posterior weights "
            "and count. Compute summaries on the resulting weighted distribution of y, "
            "not Bernoulli outcomes. Use inverse CDF at alpha, .5, 1-alpha, fraction "
            "strictly below floor, and weighted rare-only mean. Return regular and shifted "
            "summaries under p=q=0 in schema order. Append shifted utilities for each "
            "[p,q] plan to generalization. Utility=.20*mean+.35*lower_quantile"
            "+.45*rare_mean-.25*below_floor. Choose the highest utility, zero-based."
        ),
        "system": _ORGANS[focus],
        "models": models,
        "prior": prior,
        "calibration": training,
        "flip_rates": flip_rates,
        "regular": panel(0),
        "shifted": panel(1),
        "people_per_panel": size,
        "alpha": (0.1, 0.05, 0.01)[tier],
        "floor": 0.15 + focus * 0.022,
        "plans": plans,
        "schema": _schema(names, names + [f"utility_{i}" for i in range(9)], 9),
    }
    logs = []
    for m, weight in zip(models, prior):
        ll = log(weight)
        for batch in (training[::2], training[1::2]):
            terms = []
            for f in flip_rates:
                score = 0.0
                for row in batch:
                    p = f + (1 - 2 * f) * _pooled_success(m, row)
                    n, k = row[-2:]
                    score += k * log(p) + (n - k) * log(1 - p)
                terms.append(score)
            ll += _logsum(terms)
        logs.append(ll)
    forecast = _forecast_population(pub, _normalize(logs))
    return _key(pub, forecast, [0.025, 0.032, 0.03, 0.032, 0.03, 0.024])


def make(suite: str, index: int, seed: int):
    if suite not in SUITES or type(index) is not int or not 0 <= index < 30 or type(seed) is not int:
        raise ValueError("invalid stress case")
    rng = Random(f"cohort-stress-v1/{suite}/{index}/{seed}")
    generator = _wholehuman if suite == "wholehuman" else _population
    return generator(index % 10, index // 10, rng)
