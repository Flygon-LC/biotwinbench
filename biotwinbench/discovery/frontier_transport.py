"""Fictional sector transport across sites with unstable proxy correlations."""

from math import cos, sin, tanh, tau
from random import Random
from statistics import fmean


def make(seed: int):
    """Create a world. Site routing changes the inputs, never the response law."""
    if type(seed) is not int:
        raise ValueError("expected integer seed")
    rng = Random(seed)
    orders = [rng.choice((2, 3, 4)) for _ in range(4)]
    rates = [rng.choice((-2., -1., -.5, .5, 1., 2.)) for _ in range(4)]
    phases = [rng.uniform(-.65, .65) for _ in range(4)]
    weights = [rng.uniform(.9, 1.3) for _ in range(4)]
    crossing = [rng.choice((-1, 1)) * rng.uniform(.45, .8) for _ in range(4)]
    offset = rng.uniform(-.4, .4)

    def draw(site):
        start = [rng.random() for _ in range(4)]
        clock = [rng.uniform(0., 1. if site == "train" else 1.45) for _ in range(4)]
        raw = [rng.uniform(.45, 1.65) for _ in range(4)]
        if site != "train":
            raw[rng.randrange(4)] *= rng.uniform(1.6, 2.4)
        shares = [v / sum(raw) for v in raw]
        gauges = [rng.uniform(-1, 1) for _ in range(4)]
        # The site uses its gauges for routing, before the outcome is computed.
        # Calibration includes independent routes with full angular support.
        guided = rng.random() < {"train": .63, "shift": 0., "reversal": .92}[site]
        end = []
        for i in range(4):
            if guided:
                turn = (.25 if site == "train" else -.25) * gauges[i] + rng.gauss(0., .065)
                cycles = rng.randrange(orders[i])
                stop = start[i] + (turn + cycles - rates[i] * clock[i]) / orders[i]
                end.append(stop % 1.)
            else:
                end.append(rng.random())
        x = [round(v, 7) for v in start + end + clock + shares + gauges]
        angles = [tau * (orders[i] * (x[i+4]-x[i]) + rates[i] * x[i+8]) + phases[i]
                  for i in range(4)]
        values = []
        for i, angle in enumerate(angles):
            crowded = tanh(8 * (x[12+(i+1) % 4] - .25))
            signal = weights[i] * sin(angle) + crossing[i] * crowded * cos(angle)
            # Adjacent sectors exchange a smaller oscillatory component.
            signal += .28 * sin(angle - angles[i-1])
            values.append(x[12+i] * signal)
        y = offset + sum(values)
        if site == "train":
            y += rng.gauss(0., .008)
        return [x, round(y, 7)]

    public = {
        "description": (
            "Predict net signed transport in a fictional population moving through four "
            "sectors. Each row has five consecutive blocks of four aligned sector values: "
            "initial and final locations on circular tracks (turns), elapsed times, "
            "population shares and local gauge readings. Historical sites mixed guided "
            "and independent routing. Destination sites have longer journeys and more "
            "unequal shares. Gauges stop guiding routes at shift and their association "
            "reverses at reversal. Estimate the stable population response from the "
            "noisy historical outcomes. Return one scalar per row in each test block."
        ),
        "train": [draw("train") for _ in range(420)],
        "test": {},
    }
    targets = {}
    for site in ("shift", "reversal"):
        rows = [draw(site) for _ in range(48)]
        public["test"][site] = [x for x, _ in rows]
        targets[site] = [y for _, y in rows]
    return public, targets


def _identify(train, sector):
    """Select a temporal/spatial frequency pair by centered harmonic projection."""
    center = fmean(y for x, y in train)
    rows = [(tau*(x[4+sector]-x[sector]), tau*x[8+sector], x[12+sector]*(y-center))
            for x, y in train]

    def power(pair):
        k, v = pair
        a = b = 0.
        for dx, dt, wy in rows:
            angle = k*dx + v*dt
            a += wy*sin(angle)
            b += wy*cos(angle)
        return a*a + b*b

    return max(((k, v) for k in range(1, 6) for v in (-2., -1., -.5, 0., .5, 1., 2.)),
               key=power)


def _basis(x, frequencies):
    angles = [tau*(k*(x[i+4]-x[i]) + v*x[i+8]) for i, (k, v) in enumerate(frequencies)]
    row = [1.]
    for i, a in enumerate(angles):
        mass = x[12+i]
        gate = tanh(8 * (x[12+(i+1) % 4] - .25))
        row.extend(mass * v for v in (sin(a), cos(a), gate*sin(a), gate*cos(a),
                                       sin(a-angles[i-1]), cos(a-angles[i-1])))
    return row


def _fit(design, y, penalty=.001):
    """Small regularized least-squares fit with unpenalized intercept."""
    columns = list(zip(*design))
    matrix = [[sum(a*b for a, b in zip(c, d)) for d in columns + [y]] for c in columns]
    for j in range(1, len(columns)):
        matrix[j][j] += penalty
    for j in range(len(columns)):
        pivot = matrix[j][j]
        matrix[j] = [v/pivot for v in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j:
                matrix[i] = [a - row[j]*b for a, b in zip(row, matrix[j])]
    return [r[-1] for r in matrix]


def reference(public):
    """Family-aware positive control. Estimate all world parameters from observed data."""
    train = public["train"]
    frequencies = [_identify(train, i) for i in range(4)]
    coeff = _fit([_basis(x, frequencies) for x, _ in train], [y for _, y in train])
    return {site: [sum(c*v for c, v in zip(coeff, _basis(x, frequencies))) for x in rows]
            for site, rows in public["test"].items()}
