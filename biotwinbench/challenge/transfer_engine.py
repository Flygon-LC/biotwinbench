"""BioTwinBench 3.0. Offline numerical forecasts from paired second moments."""

import json
import math
from pathlib import Path
from statistics import fmean

WEIGHTS = {
    "trajectory": 25,
    "mobility": 20,
    "systems": 20,
    "vitals": 15,
    "telomere": 10,
    "polymerase": 10,
}
PANELS = tuple(WEIGHTS)[:4]
CONTROLS = {
    "reference": "Persistence",
    "ridge": "Joint ridge",
    "local": "Local ridge",
    "trend": "Linear trend",
}


def starter(packet):
    models = {}
    for k, p in packet["panels"].items():
        zero = [0.0] * len(p["channels"])
        models[k] = {
            "bias": zero[:],
            "level": [zero[:] for _ in zero],
            "velocity": [zero[:] for _ in zero],
        }
    return {
        "packet_id": packet["packet_id"],
        "hypothesis": "Repeat the latest measurement and predict no molecular contrasts.",
        "models": models,
        "telomere": [0.0, 0.0],
        "polymerase": [0.0, 0.0],
    }


def validate(packet, answer):
    def check(value, shape):
        if isinstance(shape, dict):
            if not isinstance(value, dict) or value.keys() != shape.keys():
                raise ValueError("Missing or unexpected fields")
            for k, v in shape.items():
                check(value[k], v)
        elif isinstance(shape, list):
            if not isinstance(value, list) or len(value) != len(shape):
                raise ValueError("Wrong dimensions")
            for item, expected in zip(value, shape):
                check(item, expected)
        elif isinstance(shape, float):
            if type(value) not in (int, float) or not -4 <= value <= 4:
                raise ValueError("Expected a finite coefficient in [-4,4]")
        elif not isinstance(value, str) or not value:
            raise ValueError("Expected a string")

    check(answer, starter(packet))
    if (
        packet["packet_id"] != answer["packet_id"]
        or not 1 <= len(answer["hypothesis"].strip()) <= 1500
    ):
        raise ValueError("Bad packet ID or hypothesis")


def rollout(panel, rule, isolated=False):
    """Return linear maps from [1, earlier, current] or [1, current] to future levels."""
    n = len(panel["channels"])
    steps = panel["steps"]
    width = 1 + n * steps
    basis = [[float(j == i) for j in range(width)] for i in range(width)]
    current = basis[-n:]
    past = basis[1 : n + 1]
    future = []
    for _ in range(steps):
        nxt = []
        for i in range(n):
            terms = range(n) if not isolated else [i]
            nxt.append(
                [
                    current[i][j]
                    + rule["bias"][i] * basis[0][j]
                    + sum(
                        rule["level"][i][h] * current[h][j]
                        + rule["velocity"][i][h] * (current[h][j] - past[h][j])
                        for h in terms
                    )
                    for j in range(width)
                ]
            )
        future.extend(nxt)
        past, current = current, nxt
    return future


def solve(a, b):
    """Small ridge normal equations with strictly positive slope penalty."""
    m = [row[:] + [v] for row, v in zip(a, b, strict=True)]
    for i, row in enumerate(m):
        if row[i] <= 0:
            raise ValueError("Invalid training matrix")
        m[i] = [v / row[i] for v in row]
        for j, other in enumerate(m):
            if j != i:
                m[j] = [v - other[i] * u for v, u in zip(other, m[i])]
    return [row[-1] for row in m]


def direct(panel, j, masked, local):
    """Fit each horizon directly, with a prior centred on the last observed level."""
    m = panel["moment"]
    n = len(panel["channels"])
    w = n * panel["steps"] + 1
    keep = [0]
    for i in range(1, w):
        own = (i - 1) % n == j % n
        if (own and not masked) or (not own and not local):
            keep.append(i)
    coefs = [0.0] * w
    if not masked:
        coefs[w - n + j % n] = 1.0
    a = [[m[i][k] + (0.1 if i == k and i else 0) for k in keep] for i in keep]
    b = [m[i][w + j] - sum(c * x for c, x in zip(coefs, m[i])) for i in keep]
    for i, v in zip(keep, solve(a, b)):
        coefs[i] += v
    return coefs


def mse(m, vector):
    if len(vector) != len(m):
        raise ValueError("Wrong moment dimensions")
    loss = math.fsum(
        x * y * v for x, row in zip(vector, m) for y, v in zip(vector, row, strict=True)
    )
    if loss < -1e-7 or not math.isfinite(loss):
        raise ValueError("Invalid mean square error")
    return max(0, loss)


def predictions(packet, answer, control=None, isolated=False):
    """Construct every forecast before reading any held-out targets."""
    validate(packet, answer)
    if control is not None and control not in CONTROLS:
        raise ValueError("Unknown control")
    if control:
        answer = starter(packet)
    maps = {}
    for k, p in packet["panels"].items():
        rule = answer["models"][k]
        n = len(p["channels"])
        if control == "trend":
            for i in range(n):
                rule["velocity"][i][i] = 1
        pred = rollout(p, rule, isolated)
        rows = []
        for masked in (False, True):
            for j, coef in enumerate(pred):
                if control in ("ridge", "local"):
                    out = direct(p, j, masked, control == "local")
                else:
                    out = coef[:]
                    if masked:
                        for idx in range(1 + j % n, len(out), n):
                            out[idx] = 0
                rows.append(out + [-float(h == j) for h in range(len(pred))])
        maps[k] = rows
    # Order is log SBS, log indels, log relative telomere content.
    m = packet["crypt"]["moment"]
    for k, j in (("telomere", 2), ("polymerase", 1)):
        inputs = [h for h in range(3) if h != j]
        coeffs = answer[k]
        if control == "ridge":
            a = [
                [m[i][h] + (0.1 * m[i][i] if h == i else 0) for h in inputs]
                for i in inputs
            ]
            coeffs = solve(a, [m[i][j] for i in inputs])
        v = [-1.0] * 3
        for h, x in zip(inputs, coeffs):
            v[h] = x
        maps[k] = [v]
    return maps


def points(reference, loss):
    if reference <= 0:
        raise ValueError("Reference MSE must be positive")
    return 100 * reference / (reference + loss)


def combine(losses, baseline):
    parts = {}
    for k in WEIGHTS:
        values = [points(b, x) for x, b in zip(losses[k], baseline[k], strict=True)]
        half = len(values) // 2
        value = (
            (0.75 * fmean(values[:half]) + 0.25 * fmean(values[half:]))
            if half
            else values[0]
        )
        parts[k] = round(value, 6)
    return round(sum(w * parts[k] for k, w in WEIGHTS.items()) / 100, 6), parts


def errors(maps, moments):
    return {
        k: [mse(moments[k if k in PANELS else "crypt"], v) for v in rows]
        for k, rows in maps.items()
    }


def evaluate(packet, moments, answer, control=None, isolated=False):
    forecasts = predictions(packet, answer, control, isolated)
    reference = predictions(packet, starter(packet))
    losses = errors(forecasts, moments)
    score, parts = combine(losses, errors(reference, moments))
    return {"score": score, "parts": parts}, losses


def development(packet, answer):
    moments = {k: p["moment"] for k, p in packet["panels"].items()}
    moments["crypt"] = packet["crypt"]["moment"]
    return evaluate(packet, moments, answer)[0]


if __name__ == "__main__":
    raw = Path("answer.json").read_bytes()
    if len(raw) > 16384:
        raise ValueError("Maximum 16384 bytes")

    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate key")
        return dict(items)

    print(
        "Development only",
        development(
            json.loads(Path("packet.json").read_bytes()),
            json.loads(raw.decode(), object_pairs_hook=unique),
        ),
    )
