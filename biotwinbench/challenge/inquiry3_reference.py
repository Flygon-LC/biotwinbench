"""Public-input experiment design and robust recovery for inquiry-3 and inquiry-4."""

from itertools import product
from math import copysign
from operator import mul
from random import Random

_GRID = 4096
_LENGTH = 16
_OPTIONS = tuple(product((1, 2, 3), range(3)))
_COMMON = 5  # constant, previous residual and three current inputs


def _excitation(rng):
    return [[rng.choice((-1, 1)) * rng.uniform(0.55, 1) for _ in range(3)] for _ in range(_LENGTH)]


def _probes(bounds, bins):
    low, high = bounds
    return [low + i * (high - low + 1) // bins - 1 for i in range(1, bins)]


def _narrow(bounds, probes, ys, start, rising):
    # On a monotone staircase, the minimum magnitude in a full
    # window is its first probe. Successive windows can overlap.
    low, high = bounds
    for t, k in enumerate(probes, start):
        if (ys[t] > 0) == rising:
            high = min(high, k)
        else:
            low = max(low, k + 1)
    return low, high


def _unique(bounds):
    if bounds[0] != bounds[1]:
        raise ValueError("Could not bracket a unique threshold")
    return bounds[0]


def _threshold(gate, dwell, rising, rng, run):
    """Resolve a single threshold in three runs of at least 14 bins."""
    bounds = (1, 2047)
    start = 0 if rising else dwell  # first force the on state before probing off
    bins = _LENGTH - start - dwell + 2
    for _ in range(3):
        rows = _excitation(rng)
        for t in range(start):
            rows[t][gate] = 1.0
        probes = _probes(bounds, bins)
        for t, k in enumerate(probes + [2047] * (dwell - 1), start):
            rows[t][gate] = (k if rising else -k) / _GRID
        bounds = _narrow(bounds, probes, run(rows), start + dwell - 1, rising)
    return _unique(bounds)


def _joint_thresholds(gate, dwell, rng, run):
    """Resolve both thresholds in four runs using 7 and 8 bins per run."""
    on = off = (1, 2047)
    for _ in range(4):
        rows = _excitation(rng)
        up = _probes(on, 7)
        down = _probes(off, 8)
        # Two high inputs guarantee activation before the falling sweep.
        # The last row completes its final window when dwell is two.
        levels = [*up, _GRID, _GRID, *(-k for k in down), -_GRID]
        for row, k in zip(rows, levels, strict=True):
            row[gate] = k / _GRID
        ys = run(rows)
        on = _narrow(on, up, ys, dwell - 1, True)
        off = _narrow(off, down, ys, 8 + dwell - 1, False)
    return _unique(on), _unique(off)


def _discover(rng, experiment, budget):
    runs = []

    def run(rows):
        ys = experiment(rows)["y"]
        runs.append((rows, ys))
        return ys

    rows = _excitation(rng)
    for t in range(6):
        rows[t] = [1 if t // 2 == j else -1 for j in range(3)]
    first = next((t for t, y in enumerate(run(rows)[:6]) if y > 0), None)
    if first is None:
        raise ValueError("No gate activated")
    gate, dwell = first // 2, first % 2 + 1
    if budget == 8:
        on, off = _joint_thresholds(gate, dwell, rng, run)
    else:
        on = _threshold(gate, dwell, True, rng, run)
        off = _threshold(gate, dwell, False, rng, run)
    switch = {"gate": gate, "dwell": dwell, "on": on, "off": off}
    # Keep the two branch sample sizes close, with frequent sign changes
    # and isolated pulses (especially informative when dwell is two).
    while len(runs) < budget:
        active = sum(y > 0 for _, ys in runs for y in ys)
        target = max(4, min(12, 8 * (len(runs) + 1) - active))
        best = None
        for _ in range(64):
            rows = _excitation(rng)
            error = abs(sum(_states(switch, rows)) - target)
            if best is None or error < best[0]:
                best = (error, rows)
                if error == 0:
                    break
        run(best[1])
    return switch, runs


def _states(model, rows):
    high = False
    up = down = 0
    for row in rows:
        value = row[model["gate"]] * _GRID
        up = up + 1 if value >= model["on"] else 0
        down = down + 1 if value <= -model["off"] else 0
        if up >= model["dwell"]:
            high = True
        elif down >= model["dwell"]:
            high = False
        yield high


def _history(rows, t, j, lag, mode):
    a = rows[max(0, t - lag)][j]
    b = rows[max(0, t - lag - 1)][j]
    return (a, (a + b) / 2, (a - b) / 2)[mode]


def _samples(runs):
    # Columns after the shared block are 27 candidate histories and
    # the three products of each history with the current inputs.
    records = []
    for rows, ys in runs:
        previous = 0.0
        for t, (x, y) in enumerate(zip(rows, ys, strict=True)):
            h = [_history(rows, t, j, lag, mode) for j in range(3) for lag, mode in _OPTIONS]
            features = [1.0, previous, *x, *h, *(v * w for v in x for w in h)]
            previous = y - copysign(1.25, y)
            records.append((y > 0, features, previous))
    return records


def _gram(rows):
    cols = list(zip(*rows, strict=True))
    return [[sum(map(mul, x, y)) for y in cols] for x in cols]


def _eliminate(matrix, count):
    """Eliminate regressors from a symmetric Gram matrix, response column last."""
    for k in range(count):
        pivot = matrix[k]
        if pivot[k] <= 1e-10:
            raise ValueError("Rank-deficient experiment design")
        for i in range(k + 1, len(matrix)):
            row = matrix[i]
            ratio = row[k] / pivot[k]
            for j in range(k + 1, len(row)):
                row[j] -= ratio * pivot[j]


def _columns(choices, shift):
    h = [_COMMON + j * 9 + i for j, i in enumerate(choices)]
    return h + [27 * (j + 1) + h[(j + shift) % 3] for j in range(3)]


def _screen(records):
    # Partial out the common columns once. Each remaining least-squares
    # residual needs only a 7 x 7 submatrix for six predictors plus y.
    matrices = []
    for side in (False, True):
        gram = _gram([x + [y] for state, x, y in records if state == side])
        _eliminate(gram, _COMMON)
        matrices.append(gram)
    scores = []
    for choices in product(range(9), repeat=3):
        for shift in range(3):
            indices = _columns(choices, shift) + [-1]
            cost = 0.0
            for gram in matrices:
                block = [[gram[i][j] for j in indices] for i in indices]
                _eliminate(block, 6)
                cost += block[-1][-1]
            scores.append((cost, choices, shift))
    return sorted(scores)


def _fit(rows, prior=None):
    matrix = _gram(rows)
    if prior is not None:
        # The short design can confound a history with its interaction.
        # Shrink toward the midpoints of the published magnitude intervals,
        # using the estimated signs. Uniform variances scale with width².
        intervals = ([(0.0, 0.06), (0.19, 0.10)] + [(0.05, 0.04)] * 3
                     + [(0.0925, 0.035)] * 3 + [(0.05, 0.03)] * 3)
        for j, (middle, width) in enumerate(intervals):
            weight = (0.012 / width) ** 2  # noise spans [-.006, .006]
            matrix[j][j] += weight
            matrix[j][-1] += weight * (middle if j < 2 else copysign(middle, prior[j]))
    _eliminate(matrix, 11)
    coeffs = [0.0] * 11
    for k in reversed(range(11)):
        row = matrix[k]
        coeffs[k] = (row[-1] - sum(row[j] * coeffs[j] for j in range(k + 1, 11))) / row[k]
    return coeffs


def _refit(records, choices, shift):
    cols = list(range(_COMMON)) + _columns(choices, shift)
    rows = [(state, [x[i] for i in cols] + [y]) for state, x, y in records]
    excluded = set()
    for iteration in range(3):
        branches = [_fit([row for i, (s, row) in enumerate(rows) if s == side and i not in excluded])
                    for side in (False, True)]
        errors = [row[-1] - sum(map(mul, row[:-1], branches[s])) for s, row in rows]
        if iteration == 2:
            break
        # A glitch contaminates both its own outcome and the next row's
        # feedback regressor. Never carry this exclusion into another run.
        bad = set()
        for start in range(0, len(rows), _LENGTH):
            end = start + _LENGTH
            t = max(range(start, end), key=lambda i: abs(errors[i]))
            bad.add(t)
            if t + 1 < end:
                bad.add(t + 1)
        if bad == excluded:
            break
        excluded = bad
    squared = sum(e * e for i, e in enumerate(errors) if i not in excluded)
    return squared / (len(rows) - len(excluded)), branches


def _identify(runs):
    records = _samples(runs)
    # Robustly re-estimate a short list rather than trusting the raw
    # ranking, which still includes the measurement spikes.
    best = None
    for _, choices, shift in _screen(records)[:8]:
        score, branches = _refit(records, choices, shift)
        if best is None or score < best[0]:
            lags, modes = zip(*(_OPTIONS[i] for i in choices), strict=True)
            best = score, {"lags": list(lags), "modes": list(modes), "shift": shift, "branches": branches}
    return best[1]


def _rollout(model, rows):
    y = 0.0
    for t, active in enumerate(_states(model, rows)):
        x = rows[t]
        h = [_history(rows, t, j, model["lags"][j], model["modes"][j]) for j in range(3)]
        cross = [v * h[(j + model["shift"]) % 3] for j, v in enumerate(x)]
        features = [1, y, *x, *h, *cross]
        y = sum(map(mul, features, model["branches"][active]))
        yield features, y + (1.25 if active else -1.25)


def _predict(model, rows):
    return [value for _, value in _rollout(model, rows)]


def _refine(model, runs):
    """Refit with simulated feedback, so the row after a spike stays usable."""
    for _ in range(6):
        samples = [[], []]
        for rows, ys in runs:
            trace = list(_rollout(model, rows))
            spike = max(range(_LENGTH), key=lambda t: abs(trace[t][1] - ys[t]))
            for t, (features, _) in enumerate(trace):
                if t != spike:
                    y = ys[t]
                    samples[y > 0].append([*features, y - copysign(1.25, y)])
        model["branches"] = [_fit(group, model["branches"][i]) for i, group in enumerate(samples)]


def _rivals(model):
    for key, choices in (("lags", range(1, 4)), ("modes", range(3))):
        for i, current in enumerate(model[key]):
            for value in choices:
                if current != value:
                    updated = model[key].copy()
                    updated[i] = value
                    yield {**model, key: updated}
    for shift in range(3):
        if shift != model["shift"]:
            yield {**model, "shift": shift}


def _pair(model, rng, rising):
    rows = _excitation(rng)
    gate, dwell = model["gate"], model["dwell"]
    direction = 1 if rising else -1
    for t in range(-2 * dwell, -dwell):
        rows[t][gate] = -direction
    for t in range(-dwell, -1):
        rows[t][gate] = direction
    cut = model["on" if rising else "off"]
    rows[-1][gate] = direction * cut / _GRID
    other = [*rows[:-1], rows[-1].copy()]
    other[-1][gate] = direction * (cut - 1) / _GRID
    return rows, other


def _tests(model, rng):
    for _ in range(100):
        tests = [*_pair(model, rng, True), *_pair(model, rng, False)]
        forecast = [_predict(model, rows) for rows in tests]
        # A safety margin covers the uncertainty in coefficients fit to noisy data.
        if all(any(abs(u - v) > 0.045 for x, ys in zip(tests, forecast, strict=True)
                   for u, v in zip(_predict(rival, x), ys, strict=True)) for rival in _rivals(model)):
            return tests, forecast
    raise ValueError("Could not distinguish all rival dynamics")


def solve(packet, experiment):
    """Recover a model and forecast four new tests using only public run replies."""
    if packet["track"] == "inquiry-3":
        budget = 12
    elif packet["track"] == "inquiry-4":
        budget = 8
    else:
        raise ValueError("Expected an inquiry-3 or inquiry-4 packet")
    if packet["budget"] < budget:
        raise ValueError(f"Expected at least {budget} available experiments")
    rng = Random(317401)
    switch, runs = _discover(rng, experiment, budget)
    model = {**switch, **_identify(runs)}
    if packet["track"] == "inquiry-4":
        _refine(model, runs)
    tests, forecast = _tests(model, rng)
    return {"model": model, "tests": tests, "forecast": forecast}
