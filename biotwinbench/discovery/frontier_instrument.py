"""Hidden transfer law for fictional instruments. No human data or real devices."""

from __future__ import annotations

import math
from operator import mul
from random import Random

_DESCRIPTION = (
    "Forecast the scalar resonance index of a fictional array from three synchronized "
    "instrument readouts (optical, acoustic, inertial proxies). Each eight-number block "
    "contains paired readings of a dark frame, two internal landmarks, and the sample, "
    "in acquisition order. Geometry, intensity, offsets and cross-channel interference "
    "vary even within one deployment. The shift deployment changes the operating range. "
    "The reversal deployment also reverses the instruments' handedness and a nuisance "
    "association. The underlying coupling is stable across deployments. Predict the "
    "clean index for each test row in its supplied order."
)


def _sensor(rng, angle, drift, domain):
    # Two oblique fiducials span an unknown frame. Source brightness, offset,
    # shear, orientation and gain vary by sensor and observation.
    shifted = domain == "shift"
    handedness = -1 if domain == "reversal" else 1
    rotation = rng.uniform(-math.pi, math.pi)
    skew = rng.uniform(-0.5, 0.5) + (0.8 if shifted else 0)
    u, v = math.cos(rotation), math.sin(rotation)
    sx = rng.uniform(1.8, 3.1) if shifted else rng.uniform(0.65, 1.5)
    sy = rng.uniform(0.4, 0.8) if shifted else rng.uniform(0.75, 1.7)
    ax, ay = sx * u, sx * v
    bx, by = sy * (skew * u - handedness * v), sy * (skew * v + handedness * u)
    x, y = rng.gauss(drift, 0.3), rng.gauss(-drift, 0.6)
    radius = rng.uniform(0.55, 1.45) * (1.6 if shifted else 1.0)
    r, s = radius * math.cos(angle), radius * math.sin(angle)
    return [x, y, x + ax, y + ay, x + bx, y + by, x + ax * r + bx * s, y + ay * r + by * s]


def make(seed: int) -> tuple[dict, dict]:
    """Generate a fresh instrument law. The private return contains only test outcomes."""
    rng = Random(f"instrument-v1/{seed}")
    candidates = [(i, j, k) for i in range(1, 5) for j in range(-4, 5) if j for k in range(-4, 5) if k]
    frequencies = rng.sample(candidates, rng.randint(4, 7))
    modes = [(freq, rng.uniform(0.65, 1.35), rng.uniform(-math.pi, math.pi)) for freq in frequencies]
    intercept = rng.uniform(-0.4, 0.4)

    def observe(domain):
        if domain == "shift":
            angles = [rng.vonmisesvariate(center, 1.8) for center in (0.3, 1.7, 3.2)]
            drift = rng.uniform(2.5, 4.5)
        else:
            angles = [rng.uniform(-math.pi, math.pi) for _ in range(3)]
            drift = math.cos(angles[0]) + math.sin(angles[1])
            if domain == "reversal":
                drift = -drift
        readings = [v for theta in angles for v in _sensor(rng, theta, drift, domain)]
        value = intercept + sum(
            amp * math.cos(sum(w * a for w, a in zip(freq, angles)) + phase) for freq, amp, phase in modes
        ) / math.sqrt(len(modes))
        return [round(v, 7) for v in readings], round(value, 7)

    train = [list(observe("train")) for _ in range(384)]
    test, targets = {}, {}
    for domain in ("shift", "reversal"):
        x, y = zip(*(observe(domain) for _ in range(48)))
        test[domain] = list(x)
        targets[domain] = list(y)
    return {"description": _DESCRIPTION, "train": train, "test": test}, targets


def _angles(row):
    # Express the sample in the observed landmark frame before discarding
    # brightness. Dividing by the signed determinant matters under reflection.
    result = []
    for i in (0, 8, 16):
        x, y, ax, ay, bx, by, px, py = row[i : i + 8]
        ax, ay, bx, by, px, py = ax - x, ay - y, bx - x, by - y, px - x, py - y
        det = ax * by - ay * bx
        result.append(math.atan2((ax * py - ay * px) / det, (px * by - py * bx) / det))
    return result


def _dot(x, y):
    return sum(map(mul, x, y))


def _fit(columns, response):
    """Joint least-squares fit on the small active set."""
    gram = [[_dot(a, b) for b in columns] + [_dot(a, response)] for a in columns]
    for j in range(len(gram)):
        pivot = max(range(j, len(gram)), key=lambda i: abs(gram[i][j]))
        gram[j], gram[pivot] = gram[pivot], gram[j]
        scale = gram[j][j]
        gram[j] = [v / scale for v in gram[j]]
        for i, row in enumerate(gram):
            if i != j:
                gram[i] = [a - row[j] * b for a, b in zip(row, gram[j])]
    return [row[-1] for row in gram]


def reference(public: dict) -> dict[str, list[float]]:
    """Fit a sparse periodic response using grouped orthogonal matching pursuit.

    Only the hypothesis family is known. Each iteration selects a sine/cosine
    pair and refits every active term. Test inputs enter only after fitting.
    """
    inputs, labels = zip(*public["train"])
    phases = [_angles(row) for row in inputs]
    # Include lower-order terms. Positive first nonzero frequency removes duplicates.
    candidates = {}
    for i in range(5):
        for j in range(-4, 5):
            for k in range(-4, 5):
                if (i, j, k) <= (0, 0, 0):
                    continue
                z = [i * a + j * b + k * c for a, b, c in phases]
                candidates[i, j, k] = list(map(math.cos, z)), list(map(math.sin, z))
    active = []
    columns = [[1.0] * len(labels)]
    coeff = _fit(columns, labels)
    for _ in range(14):
        residual = [y - _dot(row, coeff) for row, y in zip(zip(*columns), labels)]
        if _dot(residual, residual) < 1e-10 * len(labels):
            break
        freq = max(candidates, key=lambda w: sum(_dot(c, residual) ** 2 for c in candidates[w]))
        active.append(freq)
        columns.extend(candidates.pop(freq))
        coeff = _fit(columns, labels)

    def predict(row):
        a, b, c = _angles(row)
        features = [1.0]
        for i, j, k in active:
            angle = i * a + j * b + k * c
            features.extend((math.cos(angle), math.sin(angle)))
        return _dot(features, coeff)

    return {domain: [predict(row) for row in rows] for domain, rows in public["test"].items()}
