"""Anonymous populations in detector-specific coordinates.

Signals use a positive linear transfer model with two or three populations.
Each detector has its own arbitrary affine mixing. Only calibration histories
of length one and two are measured. The public solver recovers simultaneous
similarity classes, not individual state labels or detector calibration.
"""

from itertools import product
from math import acos, cos, fsum, isfinite, pi, sqrt
from operator import mul as multiply
from random import Random


LETTERS = "ABCDE"
WORDS = list(LETTERS) + [a + b for a, b in product(LETTERS, repeat=2)]


def eye(d):
    return [[float(i == j) for j in range(d)] for i in range(d)]


def mul(a, b):
    cols = list(zip(*b, strict=True))
    return [[fsum(map(multiply, row, col)) for col in cols] for row in a]


def add(a, b, factor=1.):
    return [[x+factor*y for x, y in zip(r, s)] for r, s in zip(a, b)]


def scale(a, x):
    return [[v*x for v in r] for r in a]


def trace(a):
    return fsum(r[i] for i, r in enumerate(a))


def _right_solve(x, y):
    """Solve A X = Y for full-row-rank X, with extra columns as checks."""
    n = len(x)
    rows = [list(r) for r in zip(*x, *y, strict=True)]
    for i in range(n):
        k = max(range(i, len(rows)), key=lambda j: abs(rows[j][i]))
        rows[i], rows[k] = rows[k], rows[i]
        pivot = rows[i][i]
        if abs(pivot) < 1e-9:
            raise ValueError("Rank deficient calibration")
        row = rows[i] = [v/pivot for v in rows[i]]
        for j, other in enumerate(rows):
            if j != i:
                rows[j] = [v-other[i]*w for v, w in zip(other, row)]
    if any(abs(v) > 1e-7 for row in rows[n:] for v in row[n:]):
        raise ValueError("Inconsistent calibration")
    return [list(col) for col in zip(*(r[n:] for r in rows[:n]), strict=True)]


def _align(blocks):
    # Normalize the block null relation by fixing its last coefficient to I.
    k = len(blocks[-1])
    x = [r for block in blocks[:-1] for r in block]
    weights = _right_solve(x, scale(blocks[-1], -1))
    return [[row[i:i+k] for row in weights] for i in range(0, len(x), k)] + [eye(k)]


def _eigenvalues(a):
    """Distinct real trace labels for a 2x2 or 3x3 matrix."""
    n = len(a)
    if n not in (2, 3):
        raise ValueError("Unsupported population count")
    mean = trace(a)/n
    centered = add(a, eye(n), -mean)
    square = mul(centered, centered)
    variance = trace(square)/n
    if not isfinite(variance) or variance < 1e-8:
        raise ValueError("Indistinguishable populations")
    if n == 2:
        return [mean-sqrt(variance), mean+sqrt(variance)]
    radius = sqrt(2*variance)
    # A double root can have large variance. At either endpoint two
    # projectors collapse, so clamping an acos argument would be unsafe.
    arg = 4*trace(mul(square, centered))/(3*radius**3)
    if not isfinite(arg) or abs(arg) >= 1 - 1e-6:
        raise ValueError("Indistinguishable populations")
    angle = acos(arg)/3
    return sorted(mean+radius*cos(angle+2*pi*i/3) for i in range(3))


def _separate(shifts, d, k):
    # Traces of the dxd blocks transform by the common kxk detector basis.
    def block(m, i, j):
        return [r[j*d:(j+1)*d] for r in m[i*d:(i+1)*d]]

    indices = range(k)
    labels = [[trace(block(shifts["A"], i, j)) for j in indices] for i in indices]
    roots = _eigenvalues(labels)
    columns = []
    for x in roots:
        # Every nonzero column of this spectral projector spans the same line.
        proj = eye(k)
        for y in roots:
            if x != y:
                proj = mul(proj, add(labels, eye(k), -y))
        col = max(zip(*proj), key=lambda v: max(map(abs, v)))
        columns.append([v/max(map(abs, col)) for v in col])
    basis = list(zip(*columns))
    inverse = _right_solve(basis, eye(k))
    systems = []
    for h in indices:
        system = {}
        for a, matrix in shifts.items():
            value = scale(eye(d), 0)
            for i, j in product(indices, repeat=2):
                value = add(value, block(matrix, i, j), inverse[h][i]*basis[j][h])
            system[a] = value
        systems.append(system)
    return systems


def recover(data):
    """Recover the cue operators from public readings, in arbitrary state bases."""
    d, k = data["states"], data["populations"]
    if k not in (2, 3):
        raise ValueError("Unsupported population count")
    slots = range(d+1)
    # Offset-free detector vectors, one column per history.
    raw = [[[[v-r[0] for v in r] for r in zip(*cell, strict=True)]
            for cell in row] for row in data["readings"]]
    # A column of detectors shares a right boundary. Across the d+1 rows each
    # population has a unique left dependence. Align the k outputs together.
    for j in slots:
        weights = _align([raw[i][j] for i in slots])
        for i in slots:
            raw[i][j] = mul(weights[i], raw[i][j])
    # The same argument across the columns leaves just ONE global mixing,
    # since the right dependence of each population is independent of i.
    weights = _align(raw[0])
    for i, j in product(slots, repeat=2):
        raw[i][j] = mul(weights[j], raw[i][j])

    panel = {
        w: [[raw[i][j][h][t] for j in range(d)]
            for h in range(k) for i in range(d)]
        for t, w in enumerate(data["words"])
    }

    def contrasts(word):
        blocks = [add(panel[word(b)], panel[word("A")], -1) for b in LETTERS[1:]]
        return [[v for part in row for v in part] for row in zip(*blocks)]

    base = contrasts(str)
    shifts = {}
    for a in LETTERS:
        forward = contrasts(lambda b: a+b)
        reverse = contrasts(lambda b: b+a)
        # Correct reversal by adding a common k-by-k multiple of the
        # antisymmetric signal. For one state position, estimate this
        # correction jointly with that position's rows of the cue shift.
        skew = add(forward, reverse, -1)
        fit = _right_solve(base + skew[::d], forward[::d])
        coefficients = [row[-k:] for row in fit]
        correction = [None]*(k*d)
        for i in range(d):
            correction[i::d] = mul(coefficients, skew[i::d])
        shifts[a] = _right_solve(base, add(forward, correction, -1))
    return _separate(shifts, d, k)


def _boundary(rng, d):
    rows = [[rng.uniform(.06, .25) + (i == j) for j in range(d)] for i in range(d)]
    rng.shuffle(rows)
    weights = [rng.uniform(.5, 1.5)/d for _ in rows]
    rows.append([fsum(r[j]*w for r, w in zip(rows, weights)) for j in range(d)])
    return rows


def _population(rng, d, h, k):
    # Positive matrices with strongly noncommuting actions. Separate trace
    # labels without publishing the entries or a parameter grid.
    system = {}
    for a in LETTERS:
        matrix = []
        perm = list(range(d))
        rng.shuffle(perm)
        for i in range(d):
            row = [rng.uniform(.01, .5)**2 + (j == perm[i])*rng.uniform(.2, .7)
                   for j in range(d)]
            if a == "A":
                row[i] = (.09+.42*h/(k-1))*rng.uniform(.8, 1.2)
            matrix.append(row)
        system[a] = matrix
    return system


def generate(rng: Random, d: int, k: int):
    if k not in (2, 3):
        raise ValueError("Unsupported population count")
    systems = [_population(rng, d, h, k) for h in range(k)]
    slots = range(d+1)
    panels = []
    for system in systems:
        left, right = _boundary(rng, d), list(zip(*_boundary(rng, d)))
        rate = rng.uniform(.07, .39)
        readings = []
        for w in WORDS:
            m = system[w[0]]
            if len(w) == 2:
                b = system[w[1]]
                m = add(scale(mul(m, b), 1-rate), mul(b, m), rate)
            readings.append(mul(mul(left, m), right))
        panels.append(readings)

    def detector(i, j):
        mixing = [[rng.uniform(-.4, .4) + (p == q)*rng.uniform(1.1, 1.6)
                   for q in range(k)] for p in range(k)]
        # Check the promised invertibility before applying the detector.
        _right_solve(mixing, eye(k))
        rng.shuffle(mixing)
        offset = [rng.uniform(-.9, .9) for _ in range(k)]
        signals = mul(mixing, [[panel[i][j] for panel in batch] for batch in panels])
        return [[round(v+b, 13) for v, b in zip(row, offset)] for row in zip(*signals)]

    data = dict(states=d, populations=k, words=WORDS,
                readings=[[detector(i, j) for j in slots] for i in slots])
    return data, systems


PROMPT = (
    "Synthetic population assay. In each of k=populations hidden groups there are d=states "
    "states and five fixed positive real d by d transfer matrices A,B,C,D,E. A word denotes "
    "their product in written order. During calibration ONLY, each group averages the word "
    "matrix over an unknown probability of reversing the entire word, fixed within the group "
    "and strictly between 0 and 1/2. At detector (i,j) each group produces one scalar, its "
    "own row vector u_i times its averaged matrix times its own column vector v_j. Boundary "
    "vectors are unknown, fixed, shared across columns for u and across rows for v. "
    "The detector applies an unknown invertible affine map to the k scalars together. "
    "This map is different at every (i,j) and fixed across words. readings[i][j][t] gives "
    "the resulting k-vector for words[t], absolute error below 1e-12. "
    "Number the groups from 0 by increasing trace of A (distinct). Use their ORIGINAL "
    "transfer matrices for the following closed histories. A history w has weight tr(w), "
    "the trace of its matrix product, times any stated extra factor. Normalize within "
    "each group only. All cues, including those in a repeated word, use the same matrices. "
)
