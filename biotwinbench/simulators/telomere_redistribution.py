"""Telomere distribution simulator from age-specific length summaries."""

import numpy as np

NAMES = ("transport", "shift", "scale", "spread", "linear", "unchanged")
GRID = (np.arange(20000) + 0.5) / 20000


def population_mean(age, male=7 / 15):
    """Lai 2023 Table 3B, descriptive mean TeSLA length in kb."""
    if age < 0 or not 0 <= male <= 1:
        raise ValueError("Outside demographic support")
    return 5.481 - 0.340 * np.log1p(age) - 0.0087 * age - 0.149 * male


def locations(x, density):
    """Equal-mass bins for each published curve."""
    if (
        density.ndim != 2
        or density.shape[1] != len(x)
        or np.any(np.diff(x) <= 0)
        or np.any(density < 0)
        or not np.isfinite(density).all()
        or not np.allclose(density.sum(1), 1)
    ):
        raise ValueError("Expected a set of probability masses")
    return np.array([np.interp(GRID, w.cumsum() - 0.5 * w, x) for w in density])


def cdf(q, z):
    return np.interp(z, q, GRID, left=0.0, right=1.0)


def enforce(q, mu):
    """Project quantiles to positive lengths with the prescribed mean."""
    if mu <= 0 or not np.isfinite(mu):
        raise ValueError("Mean must be positive")
    x = np.sort(q)
    d = len(x) * mu
    counts = np.arange(1, len(x) + 1)
    gaps = (np.cumsum(x[::-1]) - d) / counts
    shift = gaps[(x[::-1] > gaps).sum() - 1]
    return np.maximum(x - shift, 0.0)


class Distribution:
    def __init__(self, q):
        if (
            q.ndim != 2
            or q.shape[1] != len(GRID)
            or len(q) < 2
            or not np.isfinite(q).all()
            or np.min(q) < 0
            or np.any(np.diff(q, axis=1) < 0)
        ):
            raise ValueError("Need ordered observations from at least two age groups")
        self.q = q
        m = q.mean(1)
        self.average = m.mean()
        offset = m - self.average
        if offset @ offset < 1e-10:
            raise ValueError("Cannot estimate a slope")
        self.ls = offset / (offset @ offset)
        self.common = q.mean(0)
        self.velocity = self.ls @ q
        self.sd = q.std(1)
        if min(self.sd) <= 0:
            raise ValueError("Missing spread")
        self.shape = ((q - m[:, None]) / self.sd[:, None]).mean(0)
        self.shape /= self.shape.std()

    def predict(self, mu):
        delta = mu - self.average
        sigma = self.sd.mean() + delta * (self.ls @ self.sd)
        return {
            k: enforce(v, mu)
            for k, v in {
                "transport": self.common + delta * self.velocity,
                "shift": self.common + delta,
                "scale": self.common * (mu / self.average),
                "spread": mu + max(sigma, 0) * self.shape,
            }.items()
        }

    def changes(self, initial, final, z):
        a, b = self.predict(initial), self.predict(final)
        result = {k: cdf(b[k], z) - cdf(a[k], z) for k in a}
        values = np.array([cdf(q, z) for q in self.q])
        result["linear"] = (final - initial) * (self.ls @ values)
        result["unchanged"] = np.zeros(len(z))
        return result


def response(model, proportions=(0.25, 0.5)):
    """Relative change in the mean of the bottom fraction per kb of total change."""
    spread = 1 + (model.ls @ model.sd) * model.shape
    return {
        k: np.array([v[GRID < p].mean() for p in proportions])
        for k, v in [("transport", model.velocity), ("spread", spread)]
    }


def floor_response(mu, tail, floor):
    if not floor < mu or np.any(tail < floor):
        raise ValueError("Outside measurable range")
    return (tail - floor) / (mu - floor)


def paired_controls(source, mu, tail):
    """Train on a separate group's starting levels and observed losses only."""
    x, change = source.T[:2]
    distance = x[0] - x[1:]
    v = change[1:] / change[0]
    slope = distance @ (1 - v) / (distance @ distance)
    return {
        "refit": 1 - slope * (mu - tail),
        "estimated_floor": floor_response(mu, tail, x[0] - 1 / slope),
    }


def truncate_change(d, s, d0, s0, remove=1.0):
    """Difference in conditional CDF after removing a fraction below threshold."""
    initial = (1 - remove) + remove * s0
    final = (1 - remove) + remove * (s0 - d0)
    if initial <= 0 or final <= 0 or not 0 <= remove <= 1:
        raise ValueError("Invalid mass retained")
    return (d - s * remove * d0 / initial) / final
