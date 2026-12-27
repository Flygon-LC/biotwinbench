"""Check the point estimates via separate least squares fits, without model imports."""

import json
from pathlib import Path

import numpy as np

from . import sources


def design(a):
    t = (a[:, 0] - 65) / 10
    return np.column_stack([np.ones(len(a)), t, t * t, a[:, 1], t * a[:, 1]])


def compute(s, coefficient=None):
    if isinstance(s, sources.Survey):
        h = design(s.x)
        z = s.x[:, [8, 9, 7]]
        g = 100 * s.strata + s.unit
    else:
        h = design(s.trend)
        if s.trend[:, 2].max() > 0:
            h = np.column_stack([h, s.trend[:, 2]])
        z = np.column_stack([s.blood[:, 1:3], s.y])
        g = s.group
    if coefficient is None:
        err = z - h @ np.linalg.lstsq(h, z, rcond=None)[0]
        a, b, c = (err / err.std(axis=0)).T
        return float(np.linalg.lstsq((a - b)[:, None], c, rcond=None)[0][0])
    keys = np.unique(g)
    order = np.random.default_rng(3833).permutation(len(keys))
    residual = np.empty(len(g))
    step = np.empty(len(g))
    for j in range(5):
        mask = np.isin(g, keys[order % 5 == j])
        beta = np.linalg.lstsq(h[~mask], z[~mask], rcond=None)[0]
        err = z - h @ beta
        sd = err[~mask].std(0)
        residual[mask] = err[mask, 2]
        step[mask] = sd[2] * coefficient * (err[mask, 0] / sd[0] - err[mask, 1] / sd[1])

    def loss(multiplier):
        return np.sum((residual - step * multiplier) ** 2)

    opt = max(0, np.linalg.lstsq(step[:, None], residual, rcond=None)[0][0])
    return [float(100 * (1 - loss(v) / loss(0))) for v in (1, opt)]


def run(folder):
    p = sources.verify(folder)
    target = json.loads(Path(__file__).with_name("shift.json").read_text())
    coef = compute(sources.us(p, 1999))
    np.testing.assert_allclose(coef, target["slope"][0], rtol=0, atol=1e-10)
    for name, s in [
        ("us", sources.us(p, 2001)),
        ("current", sources.sweden(p, True)),
        ("future", sources.sweden(p)[1]),
    ]:
        vals = compute(s, coef)
        expected = target[name]
        np.testing.assert_allclose(
            vals,
            [expected["age"][0], expected["curve"]["best_possible"]],
            rtol=0,
            atol=1e-9,
        )
        print(name, *(round(v, 5) for v in vals))


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
