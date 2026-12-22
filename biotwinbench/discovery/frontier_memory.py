"""Time-order transfer for fictional nonlinear memory devices."""

from __future__ import annotations

from math import tanh
from random import Random

_DESCRIPTION = (
    "Each trace has 24 equally spaced signed inputs, oldest to newest. "
    "Every trial starts with the same device at rest. Predict its scalar readout "
    "immediately after the last input. The fictional device retains past "
    "coincidences, shows saturation and can respond differently to the same "
    "values in a different order. Training pairs include isolated pulses and "
    "noisy measurements. Predict clean readings on unfamiliar rhythms and "
    "amplitudes (shift), then on new alternating traces and their time reversals "
    "(reversal). Predict every trace independently in the order supplied."
)


def _trace(rng, mode):
    if mode == "pulse":
        x = [0.0] * 24
        for t in rng.sample(range(24), rng.randint(4, 10)):
            x[t] = rng.choice((-1, 1)) * rng.uniform(0.3, 1.25)
    elif mode == "shift":
        # A periodic input at a new amplitude, with jitter and phase slips.
        cycle = [rng.uniform(-1.85, 1.85) for _ in range(rng.randint(3, 10))]
        x = []
        phase = rng.randrange(len(cycle))
        for _ in range(24):
            x.append(cycle[phase] + rng.uniform(-0.17, 0.17))
            phase = (phase + (2 if rng.random() < 0.16 else 1)) % len(cycle)
    else:
        inertia = (
            rng.uniform(-0.82, -0.45) if mode == "reversal" else rng.uniform(-0.15, 0.7)
        )
        value = rng.uniform(-1.0, 1.0)
        x = []
        for _ in range(24):
            value = inertia * value + rng.uniform(-0.95, 0.95)
            x.append(value)
    return [round(v, 7) for v in x]


def make(seed: int) -> tuple[dict, dict]:
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    rng = Random(f"memory-v1/{seed}")
    lag = rng.randint(2, 8)
    sensitivity = rng.uniform(1.25, 3.75)
    persistence = rng.uniform(0.27, 0.89)
    retention = rng.uniform(0.53, 0.91)
    gain = rng.choice((-1, 1)) * rng.uniform(0.8, 1.65)
    offset = rng.uniform(-0.65, 0.65)

    def readout(trace):
        activation = [tanh(sensitivity * v) for v in trace]
        memory = output = 0.0
        for t, current in enumerate(activation):
            # Read the old memory before registering the current coincidence.
            output = retention * output + current * memory
            previous = activation[t - lag] if t >= lag else 0.0
            memory = tanh(persistence * memory + current * previous)
        return offset + gain * output

    inputs = [_trace(rng, "ordinary") for _ in range(256)]
    inputs.extend(_trace(rng, "pulse") for _ in range(48))
    for _ in range(32):
        x = _trace(rng, "ordinary")
        inputs.extend((x, x[::-1]))
    rng.shuffle(inputs)
    train = [[x, round(readout(x) + rng.gauss(0.0, 0.007), 7)] for x in inputs]
    reversal = []
    for _ in range(24):
        x = _trace(rng, "reversal")
        reversal.extend((x, x[::-1]))
    rng.shuffle(reversal)
    test = {"shift": [_trace(rng, "shift") for _ in range(48)], "reversal": reversal}
    targets = {k: [round(readout(x), 7) for x in traces] for k, traces in test.items()}
    return {"description": _DESCRIPTION, "train": train, "test": test}, targets


def _response(activated, delay, decay, tail):
    # No coincidences can be registered during the first delay ticks.
    memory = output = 0.0
    for i in range(delay, len(activated)):
        signal = activated[i]
        output = tail * output + signal * memory
        memory = tanh(decay * memory + signal * activated[i - delay])
    return output


def _affine(raw, ys):
    """Profile out the readout scale and offset by least squares."""
    mx = sum(raw) / len(raw)
    my = sum(ys) / len(ys)
    variance = sum((x - mx) ** 2 for x in raw)
    scale = sum((x - mx) * (y - my) for x, y in zip(raw, ys)) / max(variance, 1e-15)
    bias = my - scale * mx
    loss = sum((bias + scale * x - y) ** 2 for x, y in zip(raw, ys))
    return loss, scale, bias


def reference(public: dict) -> dict:
    """Estimate unknown parameters from training observations using a known structure class."""
    xs, ys = zip(*public["train"])
    cache = {}

    def activate(g):
        if g not in cache:
            cache[g] = [[tanh(g * u) for u in x] for x in xs]
        return cache[g]

    def fit(lag, g, persistence, retention, n):
        raw = [_response(x, lag, persistence, retention) for x in activate(g)[:n]]
        return _affine(raw, ys[:n])

    # Coarse search on a subset before refining the winning lag on all rows.
    n = len(xs)
    _, lag, g, a, b = min(
        (fit(d, gain, decay, tail, 72)[0], d, gain, decay, tail)
        for d in range(1, 10)
        for gain in (1.5, 2.5, 3.5)
        for decay in (0.4, 0.8)
        for tail in (0.6, 0.87)
    )
    point = [g, a, b]
    best = fit(lag, *point, n)
    steps = [0.5, 0.2, 0.14]
    for _ in range(8):
        for j, step in enumerate(steps):
            start = point[j]
            for trial in (start - step, start + step):
                if trial <= 0 or (j > 0 and trial >= 1):
                    continue
                proposed = point.copy()
                proposed[j] = trial
                result = fit(lag, *proposed, n)
                if result[0] < best[0]:
                    best, point = result, proposed
        steps = [s * 0.5 for s in steps]
    g, a, b = point
    _, scale, bias = best

    def predict(trace):
        raw = _response([tanh(g * u) for u in trace], lag, a, b)
        return round(bias + scale * raw, 7)

    return {
        k: [predict(trace) for trace in traces] for k, traces in public["test"].items()
    }
