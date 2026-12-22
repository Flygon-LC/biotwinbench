"""Predict withheld responses to re-ordered pulses from a calibration population.

Evaluator-side model prior: sparse, pure three-way lag interactions. The learner
fits a union of such blocks to input/output observations. It sees no generating
coefficients, delays, sensor selection, withheld responses or random seed.
"""

from itertools import combinations, product
from math import atan, atanh, fsum, pi, sqrt, tan, tanh
from operator import mul
from random import Random

from . import Case
from .multiplex import _right_solve

CHANNELS = {
    "pol_p1": ["copy demand", "pause", "editing", "bypass", "release"],
    "telo_p1": ["loss", "extension", "access", "trimming", "protection"],
    "ont_p1": ["relay", "inhibition", "growth", "contact", "commitment"],
    "link_p1": ["turnover", "repair", "stress", "clearance", "reserve"],
}
# Only the collection window is observed. The response within it is latent.
WINDOWS = {
    "pol_p1": [1]*11,                      # continuous recording
    "telo_p1": [0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0],
    "ont_p1": [0, 0, 0, 1, 2, 3, 2, 1, 0, 0, 0],
    "link_p1": [2, 2, 1, 0, 0, 0, 1, 2, 2, 1, 0],
}
LINKS = (
    (tanh, atanh),
    (lambda x: x/sqrt(1+x*x), lambda y: y/sqrt(1-y*y)),
    (lambda x: x/(1+abs(x)), lambda y: y/(1-abs(y))),
    (lambda x: 2*atan(x)/pi, lambda y: tan(y*pi/2)),
)
# Orthogonal contrasts on {-1, 0, +1}. Every pure third-order interaction
# has eight coordinates, independent of the generating table representation.
LEVELS = (-1, 0, 1)
CELLS = list(product(LEVELS, repeat=3))
BASIS = [[a*b*c for a, b, c in product(*[(x, 3*x*x-2) for x in cell])] for cell in CELLS]
MOTIFS = [(axes, lags) for axes in combinations(range(5), 3)
          for lags in product(range(3), repeat=3) if min(lags) == 0]


def _design(panels, window):
    # Accumulate each lagged contrast under the public collection window.
    shifts = [[[line[-t:]+line[:-t] for t in range(3)] for line in panel] for panel in panels]
    design = []
    repeated = [t for t, w in enumerate(window) for _ in range(w)]
    for (a, b, c), (i, j, k) in MOTIFS:
        rows = []
        for x in shifts:
            codes = [BASIS[13+9*u+3*v+w] for u, v, w in zip(x[a][i], x[b][j], x[c][k])]
            rows.append(list(map(sum, zip(*(codes[t] for t in repeated)))))
        cols = list(zip(*rows))
        norm = [sqrt(sum(map(mul, col, col))) for col in cols]
        design.append((cols, norm))
    return design


def _dot(x, y):
    return sum(map(mul, x, y))


def _fit(blocks, y):
    # Block matching pursuit with joint least squares after each addition.
    active = []
    residual = y
    for _ in range(7):
        def score(i):
            cols, norm = blocks[i]
            return sum((_dot(c, residual)/s)**2 for c, s in zip(cols, norm) if s)

        chosen = max((i for i in range(len(blocks)) if i not in active), key=score)
        active.append(chosen)
        cols = [c for i in active for c in blocks[i][0]]
        gram = [[_dot(c, d) for d in cols] for c in cols]
        coeff, = _right_solve(gram, [[_dot(c, y) for c in cols]])
        residual = [v-_dot(row, coeff) for row, v in zip(zip(*cols), y)]
        if max(map(abs, residual)) < 1e-6:
            return active, coeff
    raise ValueError("No sparse fit")


def recover(data):
    """Require exact calibration fit and agreement on untouched validation records."""
    panels, readings = zip(*data["calibration"])
    window = data["window"]
    blocks = _design(panels[:-20], window)
    validation = _design(panels[-20:], window)
    for forward, inverse in LINKS:
        try:
            active, coeff = _fit(blocks, [inverse(v) for v in readings[:-20]])
        except ValueError:
            continue

        def predict(design):
            cols = [c for i in active for c in design[i][0]]
            return [forward(_dot(row, coeff)) for row in zip(*cols)]

        if max(abs(x-y) for x, y in zip(predict(validation), readings[-20:])) < 1e-6:
            return {f"y{i}": v for i, v in enumerate(predict(_design(data["queries"], window)))}
    raise ValueError("Insufficient pulse calibration")


def _table(rng):
    # Center a random response table along every axis. This removes the
    # main and two-channel terms, as in a factorial interaction contrast.
    table = {key: rng.uniform(-1., 1.) for key in CELLS}
    for axis in range(3):
        table = {key: v-fsum(table[key[:axis]+(x,)+key[axis+1:]] for x in LEVELS)/3
                 for key, v in table.items()}
    size = sqrt(fsum(v*v for v in table.values()))
    return {key: v/size for key, v in table.items()}


def _assay(rng, window, count=196):
    mechanisms = [(motif, _table(rng)) for motif in rng.sample(MOTIFS, 4)]
    sensor, _ = rng.choice(LINKS)

    def response(panel):
        length = len(panel[0])
        signal = 0.
        for (axes, lags), table in mechanisms:
            signal += fsum(window[t]*table[tuple(panel[a][t-l] for a, l in zip(axes, lags))]
                           for t in range(length))
        return round(sensor(signal/2), 10)

    def history():
        return [rng.choices(LEVELS, k=11) for _ in range(5)]

    calibration = []
    for _ in range(count):
        panel = history()
        calibration.append([panel, response(panel)])
    # Matched exposures eliminate total dose as an explanation of differences.
    queries = []
    source = history()
    for _ in range(4):
        panel = [rng.sample(line, len(line)) for line in source]
        ordered = []
        for line in panel:
            phase = rng.randrange(11)
            seq = sorted(line, reverse=rng.choice((True, False)))
            ordered.append(seq[phase:]+seq[:phase])
        queries.extend([panel, ordered])
    return dict(calibration=calibration, queries=queries, window=window.copy()), {
        f"y{i}": response(panel) for i, panel in enumerate(queries)
    }


PROMPT = (
    "Predict a synthetic response to periodic drive histories. Each history has one row per "
    "channel in channels order, with eleven ticks per period. Inputs -1,0,1 represent low, "
    "baseline and high. Calibration entries are [history, signed response in (-1,1)], rounded "
    "to ten decimals. Forecast y0 through y7 for the corresponding queries. All queries "
    "preserve per-channel histograms while changing pulse timing. "
    "The exact response law is withheld. Physical priors: contributions from a few local "
    "pathways accumulate over a period, each tick weighted by the corresponding entry of "
    "window, followed by a smooth or piecewise smooth monotone "
    "saturating detector centered on zero. Each pathway measures higher-order interactions "
    "between distinct channels over at most three consecutive ticks, wrapping at the boundary. "
    "Single-channel effects and lower-order margins are subtracted. Effects can be nonmonotone "
    "and the local response law is constant over time. No noise beyond rounding. Predict signed "
    "population contrasts, not individual outcomes. This is a prediction exercise. Explain "
    "model assumptions and uncertainty."
)


def _features(panel):
    return [sum(line) for line in panel] + [sum(map(abs, line)) for line in panel]


def cases(seed):
    for tid, channels in CHANNELS.items():
        rng = Random(f"{seed}:{tid}")
        data, values = _assay(rng, WINDOWS[tid])
        data["channels"] = channels
        inferred = recover(data)
        train = [(_features(x), dict.fromkeys(values, y)) for x, y in data["calibration"]]
        shortcut = {f"y{i}": values[f"y{i-1}"] for i in (1, 3, 5, 7)}
        yield Case(tid, "L0_molecular_machinery" if tid.startswith("pol") else "L3_cellular_fate_ecm",
                   PROMPT, data, values, dict.fromkeys(values, .01), inferred,
                   shortcut, train, _features(data["queries"][0]))
