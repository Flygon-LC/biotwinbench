"""Dimensionless polymerase challenges. All dynamical laws here are fictional.

The verification path sees the rounded, noisy panel alone. Each search must
identify one parameter tuple even with a doubled measurement error envelope.
The four verification methods use complementary sampling, a second order
of conditioning, cohort balances and first-passage renewal, respectively.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from itertools import product

from . import Case


def _panel(rng, designs, query, simulate, noise):
    rows = []
    for x in designs:
        y = {k: round(v + rng.uniform(-0.99, 0.99) * noise, 10) for k, v in simulate(*x).items()}
        rows.append({"x": x, "y": y})
    rng.shuffle(rows)
    return {"rows": rows, "query": query, "max_error": noise}


def _fits(panel, evaluate, keys=None):
    for row in panel["rows"]:
        y = evaluate(*row["x"])
        if any(abs(y[k] - row["y"][k]) > 2 * panel["max_error"] for k in keys or y):
            return False
    return True


def _unique(matches):
    [choice] = matches
    return choice


def _case(number, layer, prompt, data, gold, replay, shortcut, reference, features=lambda x: x):
    return Case(
        id=f"pol_x{number}",
        layer=layer,
        prompt=(
            "This dimensionless polymerase model is synthetic. Infer the one global grid setting "
            "consistent with every calibration row. Each reported y has absolute noise at most "
            "max_error. Predict the query without noise. " + prompt
        ),
        observations=data,
        values=gold,
        tolerances={k: 0 if isinstance(v, int) else 1e-6 for k, v in gold.items()},
        recovered=replay(data),
        shortcut=shortcut,
        train=[(features(r["x"]), r["y"]) for r in data["rows"]],
        query=features(data["query"]),
        sources=[f"Synthetic model in biotwinbench/challenge/polymerase.py, inspired by {reference}."],
    )


# 15. Expected strand-resolved mosaic spectra, integrating over disjoint founder assignments.
@lru_cache(maxsize=512)
def _footprint(a, b, method):
    result = []
    c = 9
    for d in range(1, 8):
        k = 128 >> d

        def p(n, j=0):
            if method == "replay":
                # Draw the marked leaves instead of the panel.
                return math.comb(n, j) * math.comb(128 - n, k - j) / math.comb(128, k)
            if method == "iid":
                return math.comb(n, j) * (k / 128)**j * (1 - k / 128)**(n - j)
            return math.comb(k, j) * math.comb(128 - k, n - j) / math.comb(128, n)

        shared = 1 - p(a) - p(b) + p(a + b)
        triple = shared - p(c) + p(a + c) + p(b + c) - p(a + b + c)
        result.append((p(b + c) - p(a + b + c), shared, p(a, 1), triple, 1 - p(b) - p(b, 1)))
    return result


@lru_cache(maxsize=4096)
def _intensities(handoff, retention, m, z):
    spectra = []
    for d in range(1, 8):
        old = m * retention**(d - 1)
        new = z * (1 - 0.5**max(0, d - handoff + 1))
        expected = -2**d * math.expm1(-old - new)
        lead = (0.76 * old + 0.24 * new) / (old + new) if old + new else 0
        spectra.append((expected, expected * lead, expected * (1 - lead)))
    return spectra


@lru_cache(maxsize=4096)
def _intensity_replay(handoff, retention, m, z):
    old, new = m, 0
    spectra = []
    for d in range(1, 8):
        if d >= handoff:
            new = (new + z) / 2
        total = 2**d * (1 - math.exp(-old - new))
        lead = total * (0.24 + .52 * old / (old + new)) if total else 0
        spectra.append((total, lead, total - lead))
        old *= retention
    return spectra


def _mosaic(params, m, z, method="direct"):
    h, r, a, b = params
    spectrum = _intensity_replay if method == "replay" else _intensities
    weights = spectrum(h, r, m, z)
    counts = [0.0] * 5
    for (total, lead, lag), footprint in zip(weights, _footprint(a, b, method)):
        for i, factor in enumerate((total, total, lead, lag, total)):
            counts[i] += footprint[i] * factor
    return dict(zip(("a_only", "ab", "lead_single_a", "lag_abc", "multi_b"), counts))


def _mosaic_answer(params, query, method="direct"):
    m, z = query
    result = dict(zip(("handoff", "retention", "a", "b"), params))
    result.update(_mosaic(params, m, z, method))
    result.update({"swap_" + k: v for k, v in _mosaic(params, z, m, method).items()})
    return result


_MOSAIC = (range(2, 6), [i / 100 for i in range(48, 81, 4)], range(8, 19), range(4, 13))


def _mosaic_replay(data):
    params = _unique(
        p for p in product(*_MOSAIC) if _fits(data, lambda m, z: _mosaic(p, m, z, "replay"))
    )
    return _mosaic_answer(params, data["query"], "replay")


def _mosaic_case(rng):
    p = tuple(rng.choice(axis) for axis in _MOSAIC)
    query = [rng.randint(210, 320) / 100, rng.randint(8, 20) / 100]
    data = _panel(rng, [[0, .6], [.8, 0], [.6, .6], [.4, .9], [1.1, .8], [.7, 1.3], [.4, .25]],
                  query, lambda m, z: _mosaic(p, m, z), 1e-4)
    return _case(
        15, "L3_cellular_fate_ecm",
        "x=[maternal pool m, zygotic pool z]. In a complete binary cleavage tree the root at depth 0 "
        "is unmarked. At each depth d=1..7 each node gets at most one distinct new mark, inherited "
        "by all descendants. Maternal intensity starts at m at depth 1 and multiplies by retention "
        "each step. Zygotic intensity is zero before depth handoff. At depth handoff and "
        "each later step it closes half the remaining gap to z before marking. "
        "The probability of no new mark is the Poisson zero probability at summed intensity. "
        "On a mark choose the source proportional to intensities. Its leading probability is .76 "
        "for maternal and .24 for zygotic, otherwise lagging. Randomly partition the 128 leaves "
        "without replacement into A, B, C and unused panels of sizes a, b, 9 and the remainder. "
        "Report expected counts of distinct marks satisfying each criterion separately: a_only "
        "(A positive, B and C absent), ab (both positive regardless of C), lead_single_a "
        "(leading in exactly one A leaf), lag_abc (lagging in all three panels, at least one "
        "per panel), multi_b (at least two B leaves). Also report the same keys prefixed swap_ "
        "for x reversed. Recover handoff in 2..5, retention in .48 to .80 by .04, a in 8..18, "
        "b in 4..12. All integer ranges here are inclusive.",
        data, _mosaic_answer(p, query), _mosaic_replay, _mosaic_answer(p, query, "iid"),
        "OntogenyBench ont_05/11 and PolFidelityBench pol_x13",
    )


# 16. Partition before biased rebound. Marginal panels hide the within-family joint law.
@lru_cache(maxsize=4096)
def _sample(n, k, size=64):
    return tuple(math.comb(k, j) * math.comb(size - k, n - j) / math.comb(size, n)
                 for j in range(n + 1))


def _rebound(n, j, weight, load):
    odds = weight**load
    return j * odds / (n - j + j * odds)


def _moments(n, weight, radius, x, load):
    mean = second = 0
    for k in (x - radius, x + radius):
        for j, mass in enumerate(_sample(n, k)):
            p = _rebound(n, j, weight, load)
            mean += mass * p / 2
            second += mass * (p**2 + p * (1 - p) / 20) / 2
    return mean, second - mean**2


def _joint(params, query, method):
    a, b, wa, wb, radius = params
    x, load = query
    weights = [[0.0] * (b + 1) for _ in range(a + 1)]
    for k in (x - radius, x + radius):
        if method == "replay":
            # First draw a pooled bottleneck, then the A panel.
            for total, prob in enumerate(_sample(a + b, k)):
                for i, split in enumerate(_sample(a, total, a + b)):
                    if split:
                        weights[i][total - i] += prob * split / 2
        else:
            for i, pi in enumerate(_sample(a, k)):
                if pi:
                    conditional = _sample(b, k - i, 64 - a) if method == "direct" else _sample(b, k)
                    for j, pj in enumerate(conditional):
                        weights[i][j] += pi * pj / 2
    return weights


def _expanded(n, weight, load, method):
    laws = []
    for j in range(n + 1):
        p = _rebound(n, j, weight, load)
        if method == "replay":
            law = [1.0] + [0.0] * 20
            for size in range(1, 21):
                for i in range(size, 0, -1):
                    law[i] += (law[i - 1] - law[i]) * p
                law[0] *= 1 - p
        else:
            law = [math.comb(20, i) * p**i * (1 - p)**(20 - i) for i in range(21)]
        laws.append(law)
    return laws


def _bottleneck_answer(params, query, method="direct", margins=None):
    a, b, wa, wb, radius = params
    joint = _joint(params, query, method)
    a_law = _expanded(a, wa, query[1], method)
    b_law = _expanded(b, wb, query[1], method)
    result = dict(a=a, b=b, wa=wa, wb=wb, radius=radius)
    for key, laws, masses in [("a", a_law, joint), ("b", b_law, list(zip(*joint)))]:
        marginal = [sum(sum(w) * p[i] for w, p in zip(masses, laws)) for i in range(21)]
        mean = sum(i * p / 20 for i, p in enumerate(marginal))
        result[key + "_mean"] = mean
        result[key + "_var"] = sum((i / 20 - mean)**2 * p for i, p in enumerate(marginal))
        cdf = [sum(marginal[:i + 1]) for i in range(21)]
        result[key + "_p95"] = next(i for i, v in enumerate(cdf) if v >= .95) / 20
        if margins is not None:
            margins.append(min(abs(v - .95) for v in cdf))
    low = [sum(law[:4]) for law in a_law]
    high = [sum(law[11:]) for law in b_law]
    result["discordance"] = sum(
        p * low[i] * high[j] for i, row in enumerate(joint) for j, p in enumerate(row)
    )
    result["conditional"] = result["discordance"] / sum(p * sum(w) for p, w in zip(low, joint))
    return result


_SIZE = range(6, 16)
_WEIGHT = [i / 10 for i in range(7, 18)]
_RADIUS = range(2, 7)


def _bottleneck_replay(data):
    def candidates(channel):
        for n, w, r in product(_SIZE, _WEIGHT, _RADIUS):
            def estimate(x, load):
                mean, var = _moments(n, w, r, x, load)
                return {channel + "_mean": mean, channel + "_var": var}
            if _fits(data, estimate):
                yield n, w, r
    p = _unique((a, b, wa, wb, r) for (a, wa, r), (b, wb, s) in product(candidates("a"), candidates("b"))
                if r == s)
    return _bottleneck_answer(p, data["query"], "replay")


def _bottleneck_case(rng):
    a, b = rng.choices(_SIZE, k=2)
    wa, wb = rng.sample(_WEIGHT, 2)
    params = (a, b, wa, wb, rng.choice(_RADIUS))
    for _ in range(100):
        query = [rng.randint(19, 24), rng.randint(167, 215) / 100]
        margins = []
        gold = _bottleneck_answer(params, query, margins=margins)
        if min(margins) > 1e-6:
            break
    else:
        raise ValueError("Insufficient percentile margin in pol_x16")

    def observe(x, load):
        full = _bottleneck_answer(params, [x, load])
        return {k: v for k, v in full.items() if k.endswith(("_mean", "_var"))}

    data = _panel(rng, [[10, .1], [16, .5], [28, .7], [39, .6], [48, .8], [53, 1.1]],
                  query, observe, 1e-5)
    return _case(
        16, "L2_organelles_bioenergetics",
        "x=[center, load]. In this partition model an equally likely binary family type shifts "
        "the flagged count in a 64-token pool up or down by radius from center. Draw a single "
        "uniform partition without replacement into compartments A and B of sizes a and b "
        "plus leftovers. Rebound in each compartment independently given the partition draws "
        "20 tokens with replacement from that compartment. Each flagged original has weight "
        "wa (A) or wb (B) raised to load and each unflagged original weight 1. The reported "
        "measure is the flagged fraction of the 20. Calibration reports unpaired population "
        "means and variances including both family types. Recover a,b each in 6..15, radius in "
        "2..6 and wa,wb each .7 to 1.7 by .1. For query report a_mean, a_var, a_p95 and "
        "b_mean, b_var, b_p95 using the smallest fraction with CDF >= .95. For a pair sharing "
        "the same family and partition report discordance (joint probability A <= .15 and "
        "B >= .55) and conditional (probability B >= .55 given A <= .15).",
        data, gold, _bottleneck_replay,
        _bottleneck_answer(params, query, "iid"), "PolFidelityBench pol_x6 and OntogenyBench ont_11",
    )


# 17. Coupled parent-of-origin repair queues with a stress-triggered capacity loss.
_PHASE = (range(1, 5), [i / 100 for i in range(32, 57, 4)])
_CAPACITY = [i / 100 for i in range(17, 28, 2)]
_THRESHOLD = [i / 10 for i in range(12, 19)]
_PULSE = (1, .65, .4, .9, .45, .25)
_REPAIR_DESIGNS = [[1.2, .1, .83], [.18, 1.1, .92], [.48, .72, .84],
                   [.8, .44, 1.2], [.31, .39, .74], [.6, .50, .68]]


def _repair(params, paternal, maternal, energy, slow=True, margins=None):
    delay, alpha, capacity, threshold = params
    mark = [paternal, maternal]
    queue = [0.0, 0.0]
    passive = [0.0, 0.0]
    resolved = [0.0, 0.0]
    first = 0
    peak = stress = reporter = 0
    for tick in range(1, 11):
        for i, phase in enumerate((0, delay)):
            age = tick - 1 - phase
            if 0 <= age < len(_PULSE):
                transfer = alpha * _PULSE[age] * mark[i]
                mark[i] -= transfer
                queue[i] += transfer
            if tick % 2 == 0:
                passive[i] += .18 * mark[i]
                mark[i] *= .82
        available = capacity * energy / (3 if first and slow else 1)
        fraction = min(1, available / sum(queue)) if sum(queue) else 0
        for i in range(2):
            resolved[i] += fraction * queue[i]
            queue[i] *= 1 - fraction
        stress = .55 * stress + sum(queue)
        peak = max(peak, stress)
        reporter += stress / (threshold + stress)
        if margins is not None and not first:
            margins.append(abs(stress - threshold))
        if stress >= threshold and not first:
            first = tick
    return {
        "dilution": sum(passive), "weighted_service": resolved[0] + .6 * resolved[1],
        "reporter": reporter, "peak": peak, "first": first, "p_queue": queue[0],
        "m_queue": queue[1], "p_resolved": resolved[0], "m_resolved": resolved[1],
    }


@lru_cache(maxsize=2048)
def _cohorts(phase, alpha):
    # Replay a unit mass via the survival product up to each event.
    survival = [1.0]
    inflow = []
    for j in range(10):
        idx = j - phase
        hazard = alpha * _PULSE[idx] if 0 <= idx < len(_PULSE) else 0
        prior = math.prod(survival)
        inflow.append(prior * hazard)
        survival.append((1 - hazard) * (.82 if j % 2 else 1))
    return inflow, 1 - sum(inflow) - math.prod(survival)


def _repair_replay(data):
    def dilution(delay, alpha, p, m, energy):
        return {"dilution": p * _cohorts(0, alpha)[1] + m * _cohorts(delay, alpha)[1]}

    def estimate(params, p, m, energy):
        delay, alpha, capacity, threshold = params
        inflows = [[p * v for v in _cohorts(0, alpha)[0]], [m * v for v in _cohorts(delay, alpha)[0]]]
        queue = [0, 0]
        stresses = []
        residuals = []
        first = 0
        for j in range(10):
            mixed = [q + row[j] for q, row in zip(queue, inflows)]
            residual = max(0, sum(mixed) - energy * capacity / (3 if first else 1))
            queue = [v / sum(mixed) * residual for v in mixed] if residual else [0., 0.]
            residuals.append(residual)
            stresses.append(sum(q * .55**(j - t) for t, q in enumerate(residuals)))
            if not first and stresses[-1] >= threshold:
                first = j + 1
        u, v = (sum(row) - q for row, q in zip(inflows, queue))
        return {
            **dilution(delay, alpha, p, m, energy),
            "weighted_service": u + .6 * v,
            "reporter": sum(1 - threshold / (threshold + s) for s in stresses),
            "peak": max(stresses), "first": first, "p_queue": queue[0], "m_queue": queue[1],
            "p_resolved": u, "m_resolved": v,
        }

    phase = _unique(pair for pair in product(*_PHASE) if _fits(data, lambda *x: dilution(*pair, *x)))
    params = _unique(
        (*phase, c, threshold) for c, threshold in product(_CAPACITY, _THRESHOLD)
        if _fits(data, lambda *x: estimate((*phase, c, threshold), *x), data["rows"][0]["y"])
    )
    return dict(zip(("delay", "alpha", "capacity", "threshold"), params)) | estimate(params, *data["query"])


def _repair_case(rng):
    params = tuple(rng.choice(axis) for axis in (*_PHASE, _CAPACITY, _THRESHOLD))
    for _ in range(100):
        query = [rng.randint(175, 255) / 100, rng.randint(200, 310) / 100, rng.randint(40, 55) / 100]
        margins = []
        gold = _repair(params, *query, margins=margins)
        if min(margins) > 1e-5 and 0 < gold["first"] < 10:
            break
    else:
        raise ValueError("Insufficient switching margin in pol_x17")
    settings = dict(zip(("delay", "alpha", "capacity", "threshold"), params))

    def observe(*x):
        return {k: v for k, v in _repair(params, *x).items()
                if k in ("dilution", "weighted_service", "reporter", "peak")}

    data = _panel(rng, [row[:] for row in _REPAIR_DESIGNS], query, observe, 1e-5)
    return _case(
        17, "L1_regulatory_epigenome",
        "x=[paternal initial marks, maternal initial marks, energy]. Track each lane separately through "
        "ticks 1..10. All queues, stress and cumulative counters start at zero. First transfer "
        "a fraction alpha times the current pulse of remaining marks into each lane's queue. "
        "Paternal pulses [1,.65,.4,.9,.45,.25] begin at tick 1, maternal pulses are identical "
        "shifted later by delay ticks. Other pulses are zero. On every even tick remove 18% "
        "of remaining unqueued marks from each lane to passive dilution. Then resolve as much "
        "as possible of the combined queues up to capacity times energy, pro rata by queue "
        "size. Carry 55% of prior stress and add the total post-service queue size. Accumulate "
        "a reporter increment equal to stress divided by the sum of threshold and stress. "
        "The first tick stress reaches or exceeds threshold permanently cuts capacity to "
        "one third from the next tick. Report first (that tick, 0 if never), peak stress, "
        "cumulative reporter, dilution summed over both lanes and ticks, final queues "
        "p_queue and m_queue, totals p_resolved and m_resolved and weighted_service "
        "(p_resolved plus .6 times m_resolved). Recover delay 1..4, alpha .32 to .56 by "
        ".04, capacity .17 to .27 by .02 and threshold 1.2 to 1.8 by .1.",
        data, settings | gold, _repair_replay,
        settings | _repair(params, *query, slow=False), "OntogenyBench ont_07 and PolFidelityBench pol_x5",
    )


# 18. Stochastic gated collision pulses and renewal after the refractory interval.
_COLLISION = (range(5), [i / 10 for i in range(7, 16, 2)], [i / 100 for i in range(56, 87, 10)], range(2, 5))
_COOLDOWN = range(1, 5)


def _collision(params, drive, pause):
    lag, gain, retention, limit, cooldown = params
    # State is (pending collisions, cooling ticks left, event count capped at two).
    states = {(0, 0, 0): 1.0}
    events = elapsed = 0
    for t, strength in enumerate(drive):
        gated = pause[t - lag] if t >= lag else 0
        hit = -math.expm1(-gain * strength * (.18 + gated))
        nxt = {}
        for (pending, left, prior), mass in states.items():
            if left:
                state = (0, left - 1, prior)
                nxt[state] = nxt.get(state, 0) + mass
                continue
            for j in range(pending + 1):
                surviving = math.comb(pending, j) * retention**j * (1 - retention)**(pending - j)
                for new, prob in enumerate((1 - hit, hit)):
                    p = mass * surviving * prob
                    if j + new == limit:
                        state = (0, cooldown, min(2, prior + 1))
                        events += p
                        if not prior:
                            elapsed += (t + 1) * p
                    else:
                        state = (j + new, 0, prior)
                    nxt[state] = nxt.get(state, 0) + p
        states = nxt
    first = sum(v for (_, _, count), v in states.items() if count)
    return {
        "first": first, "second": sum(v for (_, _, count), v in states.items() if count == 2),
        "events": events, "pending": sum(j * v for (j, _, _), v in states.items()),
        "cooling": sum(v for (_, left, _), v in states.items() if left), "first_tick": elapsed / first,
    }


def _first_passage(params, drive, pause, start=0):
    # Probability generating polynomial of pending jobs, killed at the boundary.
    lag, gain, retention, limit = params
    delayed = [0.] * lag + pause
    live = [1.] + [0.] * (limit - 1)
    times = []
    for t in range(start, len(drive)):
        # Compose with the affine thinning polynomial via Horner.
        poly = [live[-1]]
        for coeff in reversed(live[:-1]):
            poly = [coeff] + [retention * v for v in poly]
            for i in range(len(poly) - 1):
                poly[i] += poly[i + 1] * (1 - retention) / retention
        absent = math.exp(-drive[t] * gain * (.18 + delayed[t]))
        times.append(poly[-1] * (1 - absent))
        live = [p * absent + q * (1 - absent) for p, q in zip(poly, [0.] + poly)]
    return times, sum(i * v for i, v in enumerate(live))


def _renewal(params, drive, pause):
    # Condition on first passage and restart at each possible renewal time.
    cooldown = params[-1]
    n = len(drive)
    expected = [0.] * (n + 1)
    first = [0.] * (n + 1)
    cooling = [0.] * (n + 1)
    pending = [0.] * (n + 1)
    for start in reversed(range(n)):
        times, pending[start] = _first_passage(params[:-1], drive, pause, start)
        first[start] = sum(times)
        expected[start] = first[start]
        second = 0
        for t, prob in enumerate(times, start + 1):
            restart = t + cooldown
            if restart > n:
                cooling[start] += prob
            else:
                cooling[start] += prob * cooling[restart]
                expected[start] += prob * expected[restart]
                pending[start] += prob * pending[restart]
                second += prob * first[restart]
    return {
        "first": first[0], "second": second, "events": expected[0], "pending": pending[0],
        "cooling": cooling[0], "first_tick": sum(t * p for t, p in enumerate(times, 1)) / first[0],
    }


def _collision_replay(data):
    def first_event(params, drive, pause):
        return {"first": sum(_first_passage(params, drive, pause)[0])}

    params = _unique(
        p for p in product(*_COLLISION) if _fits(data, lambda *x: first_event(p, *x))
    )
    cooldown = _unique(
        d for d in _COOLDOWN if _fits(data, lambda *x: _renewal((*params, d), *x), data["rows"][0]["y"])
    )
    return (dict(zip(("lag", "gain", "retention", "limit"), params))
            | {"cooldown": cooldown} | _renewal((*params, cooldown), *data["query"]))


def _pulse_features(x):
    drive, pause = x
    return [len(drive), sum(drive), sum(pause), max(drive), max(pause)] + [
        sum(a * b for a, b in zip(drive[lag:], pause)) for lag in _COLLISION[0]
    ]


def _collision_case(rng):
    params = tuple(rng.choice(axis) for axis in (*_COLLISION, _COOLDOWN))
    settings = dict(zip(("lag", "gain", "retention", "limit", "cooldown"), params))

    def observe(*x):
        return {k: v for k, v in _collision(params, *x).items() if k not in ("first_tick", "cooling")}

    def pulse(n, scale):
        return [round(scale * rng.randint(1, 14) / 10, 3) for _ in range(n)]

    designs = [[pulse(n, 1), pulse(n, 1)] for n in range(12, 19)]
    query = [pulse(26, 1.8), pulse(26, 1.7)]
    data = _panel(rng, designs, query, observe, 1e-5)
    return _case(
        18, "L0_molecular_machinery",
        "x=[drive, pause] holds synchronous tick sequences. Start empty and active. At each "
        "active tick each previously pending collision independently survives with probability "
        "retention. Then add one collision if a fresh Poisson draw is positive. The mean is "
        "gain times current drive times (.18 plus pause from lag ticks earlier, using zero "
        "before the series). Draws are independent. On reaching limit pending collisions "
        "count one switch, clear all pending and ignore exactly the next cooldown ticks, "
        "then resume. Both series advance throughout. Report exact ensemble statistics at "
        "end of series: first and second (probabilities of at least one and at least two "
        "switches), events (expected total switches), pending (expected number pending), "
        "cooling (probability the next tick would be ignored), first_tick (conditional mean "
        "1-based first switch tick given at least one). Recover lag 0..4, gain .7 to 1.5 by "
        ".2, retention .56 to .86 by .10, limit 2..4 and cooldown 1..4.",
        data, settings | _collision(params, *query), _collision_replay,
        settings | _collision((*params[:-1], 0), *query),
        "PolFidelityBench pol_x4/7 and OntogenyBench ont_06/23", _pulse_features,
    )


def cases(seed: int) -> list[Case]:
    """Use a distinct random stream per task so panel changes stay local."""
    return [make(random.Random(f"{seed}:pol_x{i}")) for i, make in enumerate(
        (_mosaic_case, _bottleneck_case, _repair_case, _collision_case), start=15
    )]
