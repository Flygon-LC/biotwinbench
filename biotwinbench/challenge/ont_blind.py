"""Discovery of contact preferences and topological correlations in a toy paired mosaic.

A calibration draw is a two-way conditional choice with the winner anonymized.
Its repeatability fixes the magnitude of a linear contrast in log preferences.
Five independent contrasts, their redundant companions and one orientation
constraint identify the gauge-fixed law. No large pattern is used for fitting.

On the large sheet four boundary signs separate the wrap sectors. A third
root of unity additionally tracks signed winding. All matchings in one
wrap sector have a common determinant sign before this phase is applied.
The joint probabilities of a handful of marked edges can therefore be extracted
from small minors of the signed edge kernel before projecting onto sectors.
Small sheets are counted by direct enumeration as an independent check.
"""

from __future__ import annotations

import cmath
import math
from collections import defaultdict
from functools import lru_cache
from itertools import product
from random import Random

from . import Case

_PROMPT = (
    "A synthetic epithelium is an even rectangular grid with periodic edges in both "
    "directions. Every cell belongs to exactly one adjacent pair. Index x rightward "
    "and y downward from zero. Each pair points from its black cell (even x+y) to its "
    "white neighbor in direction E,W,S or N. A mosaic's relative probability is the "
    "product of positive contact weights. These depend only on direction and black "
    "row parity and are shared across all sheet sizes. In a normalization with E "
    "on both parities and S on even rows set to one, W on even rows is below one. "
    "Calibration and checks use a 4 by 4 sheet. A string lists directions at black cells in "
    "increasing y then increasing x. For each [a,b,agreement] row, draw two independent "
    "mosaics each conditional on being one of the two listed alternatives. Agreement "
    "is the probability they coincide, with no winner labels. "
    "In checks and the query a mark [x,y,direction] indicates one specific pair. "
    "An occupied mark contributes one to K. A horizontal or vertical wrap bit is the "
    "parity of the number of pairs crossing that coordinate's periodic seam, counting "
    "both directions. Include every pair when counting crossings. Report ordinary "
    "query probabilities wrap00, wrap01, wrap10, wrap11 (horizontal bit first), "
    "mean K (mean), probability K equals two (two), and covariance of occupancy "
    "indicators of marks 0 and 1 (cov). For a second archive keep only K equal to "
    "two, then weight each retained mosaic by the product of the boosts for its "
    "occupied marks. In this archive report the probability of different wrap bits "
    "(different), probability of both bits one (both), probability mark 0 is occupied "
    "(anchor), and covariance of those same two occupancy indicators (archive_cov). "
    "For seam-crossing pairs only, add one for E or N and subtract one for W or S. "
    "Report ordinary probability that the result is congruent to 1 modulo 3 (offset), "
    "and probability of residue 2 conditional on both wrap bits one in the second "
    "archive (registered). All panel readings are rounded to 14 decimal places. Explain how you resolved "
    "the anonymous calibration and accounted for boundary-crossing correlations."
)

_DIRS = {"E": (1, 0), "W": (-1, 0), "S": (0, 1), "N": (0, -1)}
_FREE = ((0, "W"), (0, "N"), (1, "W"), (1, "N"), (1, "S"))
_BLACK = [(x, y) for y in range(4) for x in range(4) if (x+y) % 2 == 0]
_TWISTS = tuple(product((1, -1), repeat=2))


@lru_cache(maxsize=1)
def _small():
    result = {}

    def place(occupied, code, horizontal, vertical, winding):
        if len(code) == 8:
            result[code] = (horizontal, vertical, winding % 3)
            return
        x, y = _BLACK[len(code)]
        for d, (dx, dy) in _DIRS.items():
            i, j = x + dx, y + dy
            target = i % 4 + 4 * (j % 4)
            if target not in occupied:
                hx, vy = int(i != i % 4), int(j != j % 4)
                place(occupied | {target}, code + d, horizontal ^ hx, vertical ^ vy, winding + dx*hx - dy*vy)

    place(set(), "", 0, 0, 0)
    return result


def _sufficient(t):
    return [sum(y % 2 == p and a == d for (_, y), a in zip(_BLACK, t, strict=True)) for p, d in _FREE]


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b, strict=True))


def _fit(agreement):
    constraints = []
    for a, b, prob in agreement:
        row = [x-y for x, y in zip(_sufficient(a), _sufficient(b))]
        mag = 2 * math.atanh(math.sqrt(2 * prob - 1))
        constraints.append((row, mag))
    # Pivoting the contrasts also gives the map from signed measurements to log weights.
    independent, pivots = [], []
    for row, mag in constraints:
        reduced = row + [float(i == len(independent)) for i in range(5)]
        for j, old in pivots:
            reduced = [u - reduced[j]*v for u, v in zip(reduced, old)]
        j = max(range(5), key=lambda i: abs(reduced[i]))
        if abs(reduced[j]) < 1e-8:
            continue
        reduced = [a / reduced[j] for a in reduced]
        pivots = [(i, [a-v[j]*b for a, b in zip(v, reduced)]) for i, v in pivots]
        pivots.append((j, reduced))
        independent.append(mag)
        if len(independent) == 5:
            break
    if len(independent) != 5:
        raise ValueError("contact contrasts lack rank")
    solutions = []
    for signs in product((-1, 1), repeat=5):
        rhs = [a*s for a, s in zip(independent, signs)]
        x = [_dot(row[5:], rhs) for _, row in sorted(pivots)]
        if x[0] < 0 and all(abs(abs(_dot(row, x)) - mag) < 1e-8 for row, mag in constraints):
            solutions.append(x)
    if len(solutions) != 1:
        raise ValueError("unresolved anonymous comparisons")
    return list(map(math.exp, solutions[0]))


def _det(rows):
    """Partial pivoting on small marked-edge minors."""
    x = [list(r) for r in rows]
    z = 1.
    for i in range(len(x)):
        j = max(range(i, len(x)), key=lambda k: abs(x[k][i]))
        if abs(x[j][i]) < 1e-14:
            return 0.
        if i != j:
            x[i], x[j] = x[j], x[i]
            z = -z
        z *= x[i][i]
        for row in x[i+1:]:
            f = row[i] / x[i][i]
            for k in range(i+1, len(x)):
                row[k] -= f*x[i][k]
    return z


def _events(kernel, replay):
    n = len(kernel)
    result = []
    if replay:
        # All inclusion moments, then invert on the subset lattice.
        for mask in range(1 << n):
            ids = [i for i in range(n) if (mask >> i) & 1]
            result.append(_det([[kernel[i][j] for j in ids] for i in ids]))
        for i in range(n):
            for mask in range(1 << n):
                if not mask & (1 << i):
                    result[mask] -= result[mask | (1 << i)]
    else:
        # Coefficients of the full multivariate occupancy generating determinant.
        complement = [[(i == j) - v for j, v in enumerate(row)] for i, row in enumerate(kernel)]
        for mask in range(1 << n):
            result.append(_det([row if mask & (1 << i) else complement[i]
                                for i, row in enumerate(kernel)]))
    return result


@lru_cache(maxsize=64)
def _roots(n, twist, residue):
    return tuple(cmath.exp(1j * math.pi * (2*i + (twist < 0) + 2*residue/3) / n) for i in range(n))


def _twisted(weights, design, hx, hy, replay, residue):
    """Fourier blocks on two-by-two cells. Green entries use unwrapped white locations."""
    m, n = design["width"] // 2, design["height"] // 2
    west, north, west1, north1, south1 = weights
    marks = design["marks"]
    columns = [(x//2, y//2, y % 2) for x, y, _ in marks]
    rows, factors = [], []
    # Two equivalent sign conventions. Black and white types are indexed by row parity.
    vertical = (1., -1.) if replay else (1j, 1j)
    for x, y, d in marks:
        dx, dy = _DIRS[d]
        rows.append(((x+dx)//2, (y+dy)//2, (y+dy) % 2))
        factor = weights[_FREE.index((y % 2, d))] if (y % 2, d) in _FREE else 1.
        factors.append(factor * (vertical[y % 2] if dy else 1.))
    # Group equal separations and evaluate only entries used by the marked contacts.
    coords = [[(i-x, j-y, 2*a+b) for x, y, b in columns] for i, j, a in rows]
    needed = sorted({key for row in coords for key in row})
    zs, ws = _roots(m, hx, residue), _roots(n, hy, -residue)
    zpow = [[z**i for i, _, _ in needed] for z in zs]
    wpow = [[w**j for _, j, _ in needed] for w in ws]
    coeffs = [a for _, _, a in needed]
    sums = [0j] * len(needed)
    logs, phase = [], 1.
    for z, zp in zip(zs, zpow):
        a, d = 1 + west / z, z + west1
        for w, wp in zip(ws, wpow):
            b, c = vertical[0] * (1 + north / w), vertical[1] * (north1 + south1 * w)
            det = a*d - b*c
            if abs(det) < 1e-7:
                raise ValueError("singular boundary draw")
            logs.append(math.log(abs(det)))
            phase *= det / abs(det)
            inv = (d/det, -b/det, -c/det, a/det)
            for idx, k in enumerate(coeffs):
                sums[idx] += zp[idx] * wp[idx] * inv[k]
    green = dict(zip(needed, sums))
    kernel = [[factor * green[key] / (m*n) for key in row] for row, factor in zip(coords, factors)]
    return math.fsum(logs), phase, _events(kernel, replay)


def _law(weights, design, replay=False):
    # The opposite third-root twist is the complex conjugate of the first.
    pieces = [_twisted(weights, design, h, v, replay, r) for r in (0, 1) for h, v in _TWISTS]
    reference = max(z for z, _, _ in pieces)
    signed = [[s * math.exp(z - reference) * p for p in dist] for z, s, dist in pieces]
    raw = {}
    for h, v, winding in product((0, 1), (0, 1), range(3)):
        phase = cmath.exp(-2j * math.pi * winding / 3)
        signs = [x**h * y**v for x, y in _TWISTS]
        for mask, terms in enumerate(zip(*signed)):
            marginal = [terms[i].real + 2 * (phase * terms[i+4]).real for i in range(4)]
            raw[h, v, mask, winding] = abs(_dot(marginal, signs))
    z = math.fsum(raw.values())
    return {k: p / z for k, p in raw.items()}


def _readout(law, boosts):
    weights = {k: p * math.prod(a for j, a in enumerate(boosts) if (k[2] >> j) & 1)
               for k, p in law.items() if k[2].bit_count() == 2}
    total = math.fsum(weights.values())
    archive = {k: p / total for k, p in weights.items()}

    def prob(pop, event):
        return math.fsum(p for k, p in pop.items() if event(*k))

    def covariance(pop):
        return (prob(pop, lambda h, v, s, r: s & 3 == 3)
                - prob(pop, lambda h, v, s, r: s & 1) * prob(pop, lambda h, v, s, r: s & 2))

    out = {f"wrap{a}{b}": prob(law, lambda h, v, s, r: (h, v) == (a, b))
           for a, b in product((0, 1), repeat=2)}
    return dict(out, mean=math.fsum(p * k[2].bit_count() for k, p in law.items()),
                two=prob(law, lambda h, v, s, r: s.bit_count() == 2), cov=covariance(law),
                different=prob(archive, lambda h, v, s, r: h != v),
                both=prob(archive, lambda h, v, s, r: h and v),
                anchor=prob(archive, lambda h, v, s, r: s & 1), archive_cov=covariance(archive),
                offset=prob(law, lambda h, v, s, r: r == 1),
                registered=prob(archive, lambda h, v, s, r: h and v and r == 2)
                / prob(archive, lambda h, v, s, r: h and v))


def _small_weights(q):
    return {t: math.prod(q.get((y % 2, d), 1000) for (_, y), d in zip(_BLACK, t)) for t in _small()}


def recover(data):
    return _readout(_law(_fit(data["comparisons"]), data["query"], replay=True), data["query"]["boosts"])


def _checks(rng, small):
    rows = []
    total = sum(small.values())
    for _ in range(8):
        t = rng.choice(list(small))
        marks = [[*_BLACK[k], t[k]] for k in rng.sample(range(8), 5)]
        counts = defaultdict(int)
        for other, wt in small.items():
            counts[sum(other[_BLACK.index((x, y))] == d for x, y, d in marks)] += wt
        rows.append(dict(marks=marks, two=round(counts[2] / total, 14),
                         mean=round(sum(k*p for k, p in counts.items()) / total, 14)))
    return rows


def _calibrate(rng, small):
    rows = []
    labels = list(small)
    while len(rows) < 18:
        a, b = rng.sample(labels, 2)
        u, v = small[a], small[b]
        if abs(u-v) * 100 < u+v:
            continue
        rows.append([a, b, round((u*u + v*v) / (u+v)**2, 14)])
    return rows


def _features(marks):
    counts = [sum(edge[2] == d for edge in marks) for d in _DIRS]
    return counts + [sum(y % 2 for _, y, _ in marks), len({x for x, _, _ in marks}),
                     len({y for _, y, _ in marks})]


def cases(seed: int) -> list[Case]:
    rng = Random(f"ont_b1:{seed}")
    for _ in range(40):
        # Keep the long-range sector effects resolvable by avoiding a frozen bulk phase.
        west, north, south1 = rng.randint(911, 969), rng.randint(1032, 1099), rng.randint(840, 1160)
        units = [west, north, round(rng.randint(985, 1015)*1000/west),
                 round(rng.randint(975, 1025)*south1/north), south1]
        small = _small_weights(dict(zip(_FREE, units)))
        pairs = _calibrate(rng, small)
        try:
            _fit(pairs)
        except ValueError:
            continue
        break
    else:
        raise ValueError("could not identify all contact contrasts")
    w, h = rng.choice([36, 38, 42]), rng.choice([40, 44, 46])
    marks = [[0, 0, "W"], [w-1, 1, "W"], [1, 1, "N"], [w-3, h-1, "S"],
             [2*rng.randrange(2, w//2-1), 2*rng.randrange(2, h//2-1), rng.choice(list(_DIRS))]]
    query = dict(width=w, height=h, marks=marks, boosts=rng.sample(range(1, 10), 5))
    data = dict(comparisons=pairs, checks=_checks(rng, small), query=query)
    law = _law([i/1000 for i in units], query)
    gold = _readout(law, query["boosts"])
    replay = recover(data)
    if not all(abs(gold[k]-replay[k]) <= 2e-8 for k in gold):
        raise ValueError("Unstable mosaic recovery")
    return [Case(
        id="ont_b1", layer="L3_cellular_fate_ecm", prompt=_PROMPT, observations=data, values=gold,
        tolerances=dict.fromkeys(gold, 2e-6), recovered=replay,
        shortcut={"cov": 0., "archive_cov": 0.},
        train=[(_features(row["marks"]), dict(mean=row["mean"], two=row["two"])) for row in data["checks"]],
        query=_features(marks), sources=["Synthetic periodic mosaic inspired by OntogenyBench ont_09/11."],
    )]
