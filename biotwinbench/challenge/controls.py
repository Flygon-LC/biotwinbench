"""Small, deterministic black-box controls. They never see latent parameters."""

import math
import random
from statistics import fmean

from . import Case


def _fit(x, y, q, penalty=1e-5):
    """Ridge with an unpenalized intercept and partial-pivot elimination."""
    rows = [[1.0, *r] for r in x]
    cols = list(zip(*rows, strict=True))
    n = len(cols)
    matrix = []
    for i, a in enumerate(cols):
        row = [sum(v*w for v, w in zip(a, b)) for b in [*cols, y]]
        if i:
            row[i] += penalty
        matrix.append(row)
    for i in range(n):
        j = max(range(i, n), key=lambda k: abs(matrix[k][i]))
        matrix[i], matrix[j] = matrix[j], matrix[i]
        pivot = matrix[i][i]
        matrix[i] = [v/pivot for v in matrix[i]]
        for j, row in enumerate(matrix):
            if j != i:
                matrix[j] = [a-row[i]*b for a, b in zip(row, matrix[i])]
    return sum(row[-1]*v for row, v in zip(matrix, [1.0, *q], strict=True))


def _predict(x, y, q):
    # Scale each feature from the calibration set. Constant columns carry no information.
    cols = list(zip(*x, strict=True))
    means = list(map(fmean, cols))
    spans = [max(c)-min(c) for c in cols]

    def scale(row):
        return [(v-m)/s if s else 0.0 for v, m, s in zip(row, means, spans, strict=True)]

    x, q = list(map(scale, x)), scale(q)
    mean = fmean(y)
    span = max(y)-min(y) or 1
    z = [(v-mean)/span for v in y]
    near = min(range(len(x)), key=lambda i: math.dist(q, x[i]))
    yield "nearest", y[near]
    yield "equilibrium", mean
    # Independent additive effects estimated by marginal regressions.
    yield "additive", mean + span * sum(
        _fit([[r[i]] for r in x], z, [v]) for i, v in enumerate(q)
    )
    yield "ridge", mean + span * _fit(x, z, q)

    # Directional [2/1] Padé with a linearized denominator.
    def project(r):
        return sum(v*w for v, w in zip(r, q)) / (math.hypot(*q) or 1)

    t = [project(r) for r in x]
    u = project(q)
    design = [[v, v*v, -v*b] for v, b in zip(t, z)]
    num = _fit(design, z, [u, u*u, 0])
    den = 1 + _fit(design, z, [u, u*u, u]) - num
    yield "pade", mean + span * num / (den if abs(den) > 1e-9 else 1e-9)

    # Fit a single-pool relaxation ODE y'=k(c-y) on the projected axis.
    best = math.inf
    for rate in (0.25, 1.0, 3.0, 8.0):
        h = [math.exp(-rate*(v-min(t))) for v in t]
        center = fmean(h)
        slope = sum((a-center)*b for a, b in zip(h, z))/(sum((a-center)**2 for a in h)+1e-10)
        err = sum((slope*(a-center)-b)**2 for a, b in zip(h, z))
        if err < best:
            best = err
            pred = slope*(math.exp(-rate*(u-min(t)))-center)
    yield "one_pool", mean + span*pred

    rng = random.Random(817)
    hidden = [[rng.uniform(-3, 3) for _ in range(len(q)+1)] for _ in range(10)]

    def quadratic(r):
        return r + [a*b for i, a in enumerate(r) for b in r[i:]]

    def tanh(r):
        return [math.tanh(w[0]+sum(a*b for a, b in zip(w[1:], r))) for w in hidden]

    # Bound the quadratic basis size on very wide panels.
    for name, fn in (("quadratic", quadratic), ("random_feature_mlp", tanh)):
        rows = [fn(r)[:30] for r in x]
        yield name, mean + span*_fit(rows, z, fn(q)[:30], 0.001)


def controls(case: Case):
    """Give every probe correct non-target outputs so partial baselines cannot fail by omission."""
    if not case.shortcut or not case.shortcut.keys() <= case.values.keys():
        raise ValueError(f"{case.id}: invalid structural probe")
    yield "structural", {**case.values, **case.shortcut}
    if not case.train:
        return
    x, y = zip(*case.train, strict=True)
    if (len(x) < 5 or not case.query or not y[0] or not y[0].keys() <= case.values.keys()
            or any(row.keys() != y[0].keys() for row in y)):
        raise ValueError(f"{case.id}: invalid regression panel")
    predictions = {}
    fits = {}
    for key in y[0]:
        targets = tuple(r[key] for r in y)
        if targets not in fits:
            fits[targets] = list(_predict(x, targets, case.query))
        for name, value in fits[targets]:
            if not math.isfinite(value):
                raise ValueError(f"{case.id}: nonfinite control {name}")
            predictions.setdefault(name, dict(case.values))[key] = value
    yield from predictions.items()
