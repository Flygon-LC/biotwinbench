"""Affine two-step forecasts from aggregate four-visit second moments.

Standalone standard library module shared with entrants. A channel forecast is
an intercept and coefficients on the first two visits. Future measurements are
used only by the loss and by fitting the training-only regression controls.
"""

import math

PENALTY = 0.25


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _unit(width, column):
    row = [0.0] * width
    row[column] = 1.0
    return row


def _inputs(d):
    return [_unit(1 + 2 * d, 1 + j) for j in range(2 * d)]


def _loss(moment, prediction, target):
    """Compute E[(prediction - target)^2] using only the relevant coordinates."""
    p = len(prediction)
    error = math.fsum(
        [
            moment[target][target],
            -2 * _dot(prediction, moment[target][:p]),
            *(
                w * _dot(prediction, row[:p])
                for w, row in zip(prediction, moment[:p], strict=True)
            ),
        ]
    )
    # A rounded Gram matrix can be slightly indefinite at a perfect fit.
    tolerance = 5.01e-10 * (1 + math.fsum(abs(w) for w in prediction)) ** 2
    if not math.isfinite(error) or error < -tolerance:
        raise ValueError("Invalid second moment or forecast")
    return max(0.0, error)


def _validate(model, d):
    def vector(v):
        return (
            isinstance(v, (tuple, list))
            and len(v) == d
            and all(type(x) in (int, float) and math.isfinite(x) for x in v)
        )

    if (
        not isinstance(model, dict)
        or set(model) != {"a", "b", "bias"}
        or not vector(model["bias"])
        or any(
            not isinstance(m, (tuple, list)) or len(m) != d or not all(map(vector, m))
            for m in (model["a"], model["b"])
        )
    ):
        raise ValueError("Expected finite square a and b matrices and a bias vector")


def clinical(panel, model, *, masked=False, diagonal=False):
    """Return MSE[horizon][channel] for a frozen affine recurrence.

    With masked=True, each target loses both of its own original inputs. With
    diagonal=True, each channel evolves independently through both steps.
    """
    d = len(panel["names"])
    _validate(model, d)
    inputs = _inputs(d)
    old, current = inputs[:d], inputs[d:]
    losses = []
    for h in range(2):
        future = []
        for i in range(d):
            forecast = current[i].copy()
            forecast[0] += model["bias"][i]
            for j in range(d):
                if diagonal and i != j:
                    continue
                a, b = model["a"][i][j], model["b"][i][j]
                for k, (v, u) in enumerate(zip(current[j], old[j], strict=True)):
                    forecast[k] += a * v + b * (v - u)
            future.append(forecast)
        errors = []
        for i, row in enumerate(future):
            # Composing first preserves every indirect path. Zeroing these
            # coefficients is equivalent to masking before the first update.
            pred = row.copy()
            if masked:
                pred[1 + i] = pred[1 + d + i] = 0.0
            errors.append(_loss(panel["moment"], pred, 1 + (2 + h) * d + i))
        losses.append(errors)
        old, current = current, future
    return losses


def _solve(matrix, rhs):
    """Solve the positive definite penalized normal equations."""
    n = len(rhs)
    for k in range(n):
        if matrix[k][k] <= 0:
            raise ValueError("Invalid training moment matrix")
        for i in range(k + 1, n):
            r = matrix[i][k] / matrix[k][k]
            for j in range(k + 1, n):
                matrix[i][j] -= r * matrix[k][j]
            rhs[i] -= r * rhs[k]
    for k in reversed(range(n)):
        rhs[k] = (rhs[k] - _dot(matrix[k][k + 1 :], rhs[k + 1 :])) / matrix[k][k]
    return rhs


def _ridge(moment, indices, target, width):
    gram = [[moment[i][j] for j in indices] for i in indices]
    for j in range(1, len(indices)):  # Leave the intercept unpenalized.
        gram[j][j] += PENALTY
    beta = _solve(gram, [moment[i][target] for i in indices])
    forecast = [0.0] * width
    for j, weight in zip(indices, beta, strict=True):
        forecast[j] = weight
    return forecast


def control(train, panel, method, *, masked=False):
    """Score persistence, trend, direct ridge or own-channel ridge (local)."""
    if method not in ("persistence", "trend", "ridge", "local"):
        raise ValueError("Unknown control")
    if train["names"] != panel["names"]:
        raise ValueError("Mismatched channel order")
    d = len(panel["names"])
    p = 1 + 2 * d
    losses = []
    for h in (1, 2):
        errors = []
        for i in range(d):
            first, last = 1 + i, 1 + d + i
            target = 1 + (1 + h) * d + i
            if method in ("persistence", "trend"):
                pred = [0.0] * p
                if not masked:
                    step = h if method == "trend" else 0
                    pred[first], pred[last] = -step, 1 + step
            else:
                indices = [0] + [
                    j
                    for j in range(1, p)
                    if (method == "ridge" or j in (first, last))
                    and not (masked and j in (first, last))
                ]
                pred = _ridge(train["moment"], indices, target, p)
            errors.append(_loss(panel["moment"], pred, target))
        losses.append(errors)
    return losses
