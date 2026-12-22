"""Paired response in two simulated environments. All units are arbitrary."""

from math import tanh
from random import Random
from statistics import fmean
from itertools import combinations

D = 6
SHAPES = (1.8, 4.2)
CENTERS = (-0.55, 0.0, 0.55)


def _dictionary():
    for i, j in combinations(range(D), 2):
        for loc1 in CENTERS:
            for loc2 in CENTERS:
                for k in SHAPES:
                    yield i, j, loc1, loc2, k


def _basis(x, term):
    i, j, a, b, k = term
    return tanh(k * (x[D + i] - a)) * tanh(k * (x[D + j] - b)) - tanh(k * (x[i] - a)) * tanh(k * (x[j] - b))


def make(seed):
    rng = Random(f"contrast-v1/{seed}")
    choices = list(_dictionary())
    rng.shuffle(choices)
    terms = {}
    for term in choices:
        if all(prev[:2] != term[:2] for prev in terms):
            terms[term] = rng.choice([-1, 1]) * rng.uniform(0.55, 1.45)
            if len(terms) == 5:
                break

    def case(kind):
        before = [rng.uniform(-1, 1) for _ in range(D)]
        if kind == "shift":
            after = [rng.uniform(-1.6, 1.6) for _ in range(D)]
        elif kind == "reversal":
            after = [-v + rng.uniform(-0.38, 0.38) for v in before]
            after[rng.randrange(D)] = rng.uniform(-1, 1)
        else:
            after = [rng.uniform(-1.1, 1.1) if rng.random() < 0.65 else v for v in before]
            j = rng.randrange(D)
            after[j] = rng.uniform(-1.1, 1.1)
        x = [round(v, 7) for v in before + after]
        y = sum(coef * _basis(x, t) for t, coef in terms.items())
        if kind == "train":
            y += rng.gauss(0, 0.05)
        return [x, round(y, 7)]

    train = [case("train") for _ in range(352)]
    test, targets = {}, {}
    for kind in ("shift", "reversal"):
        rows = [case(kind) for _ in range(48)]
        test[kind] = [x for x, _ in rows]
        targets[kind] = [y for _, y in rows]
    return dict(
        description=(
            "Paired contrasts. Each row is six coordinates before and the same six after a change. "
            "Predict the signed change in one stable, bounded system response. Several joint effects "
            "can switch on, saturate and oppose each other. Training contrasts have small independent "
            "measurement errors. Deployment includes larger movements and reversals."
        ),
        train=train,
        test=test,
    ), targets


def reference(public):
    """Sparse nonlinear basis search on training pairs, including local support swaps."""
    xs, y = zip(*public["train"])
    cols = {t: [_basis(x, t) for x in xs] for t in _dictionary()}
    norm = {t: sum(x * x for x in v) for t, v in cols.items()}
    resid = list(y)
    weights = {}
    for sweep in range(8):
        old = weights.copy()
        for term in list(weights) if sweep else [None] * 5:
            if term is not None:
                w = weights.pop(term)
                resid = [r + w * x for r, x in zip(resid, cols[term])]

            def gain(t):
                return sum(a * b for a, b in zip(cols[t], resid)) ** 2 / max(norm[t], 1e-12)

            t = max((u for u in cols if u not in weights), key=gain)
            w = sum(a * b for a, b in zip(cols[t], resid)) / max(norm[t], 1e-12)
            weights[t] = w
            resid = [r - w * x for r, x in zip(resid, cols[t])]
        if (
            sweep
            and old.keys() == weights.keys()
            and fmean(abs(old[t] - w) for t, w in weights.items()) < 0.0001
        ):
            break
    return {
        k: [sum(w * _basis(x, t) for t, w in weights.items()) for x in rows]
        for k, rows in public["test"].items()
    }
