"""Observed-state extensions for TeloBench. All fits use training trajectories only."""

import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np


def weights(groups):
    """Equal line mass, equal series mass within line, equal rows within series."""
    sizes = Counter(groups)
    counts = Counter(line for line, _ in sizes)
    return np.array([1 / (len(counts) * counts[g[0]] * sizes[g]) for g in groups])


@dataclass(frozen=True)
class Transition:
    offset: np.ndarray
    matrix: np.ndarray

    def __call__(self, state):
        return self.offset + np.asarray(state) @ self.matrix


def fit(x, y, w, penalty):
    """Weighted affine ridge with an unpenalized intercept and training scales."""
    w = w / w.sum()
    center, mean = w @ x, w @ y
    scale = np.sqrt(w @ ((x - center) ** 2))
    scale[scale < 1e-10] = 1
    z = (x - center) / scale
    left = z.T * w
    beta = np.linalg.solve(left @ z + penalty * np.eye(x.shape[1]), left @ (y - mean))
    beta = beta / scale[:, None]
    return Transition(mean - center @ beta, beta)


def train(x, y, groups):
    """Choose one shrinkage level by leaving out entire lines inside training."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) != len(groups) or len(y) != len(groups) or len(groups) == 0:
        raise ValueError("Invalid training row count")
    y = y.reshape(len(groups), -1)
    if x.ndim != 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite training observations")
    w = weights(groups)
    ids = np.array([k for k, _ in groups])
    if len(set(ids)) < 2:
        raise ValueError("Need at least two training lines")
    grid = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    risk = np.zeros(len(grid))
    for line in sorted(set(ids)):
        test = ids == line
        for j, penalty in enumerate(grid):
            rule = fit(x[~test], y[~test], w[~test], penalty)
            risk[j] += w[test] @ ((rule(x[test]) - y[test]) ** 2).mean(axis=1)
    return fit(x, y, w, grid[np.argmin(risk)])


def features(history, target, gap):
    """Make a single state at cutoff. No access to later outcomes or visit activity."""
    last = history[-1]
    if not 1 <= gap <= 9 or last["assays"][target] is None:
        return None
    previous = [r for r in history[:-1] if r["assays"][target] is not None]
    rna = [r for r in history if r["rna"] is not None]
    if not previous or not rna or last["p"] - rna[-1]["p"] > 3:
        return None
    current = last["assays"][target]
    before = previous[-1]["assays"][target]
    own = [
        last["p"],
        last["day"],
        last["div"],
        gap,
        current,
        current - before,
        last["p"] - previous[-1]["p"],
    ]
    other = []
    for k in range(3):
        if k != target:
            available = [r for r in history if r["assays"][k] is not None]
            if not available:
                return None
            other.extend([available[-1]["assays"][k], last["p"] - available[-1]["p"]])
    return own + other + [last["p"] - rna[-1]["p"]] + rna[-1]["rna"]


def physical_series(series, target):
    rows = []
    for i, s in enumerate(series):
        end = None
        for j, visit in enumerate(s["visits"]):
            if visit["assays"][target] is None:
                continue
            if end is not None:
                gap = visit["p"] - s["visits"][end - 1]["p"]
                if gap <= 4 and (target != 2 or gap == 1):
                    x = features(s["visits"][:end], target, gap)
                    if x is not None:
                        rows.append(((s["line"], i), x, visit["assays"][target] - x[4]))
            end = j + 1
    return rows


def physical_folds(rows, panels):
    """Refit every comparison on identical rows, never splitting a donor line."""
    groups, x, y = zip(*rows, strict=True)
    x = np.array(x)
    y = np.array(y)
    ids = np.array([k for k, _ in groups])
    fields = {
        "own": x[:, :7],
        "physical": x[:, :12],
        "cycling": x[:, [*range(12), 16]],
        "linked": x[:, :16],
    }
    for i, name in enumerate(panels):
        fields["without_" + name] = np.delete(x[:, :16], 12 + i, axis=1)
    output = {
        "last": np.zeros(len(x)),
        "average": -x[:, 5] / 2,
        "shared": np.zeros(len(x)),
        **{k: np.zeros(len(x)) for k in fields},
    }
    for line in sorted(set(ids)):
        test = ids == line
        training = [g for g in groups if g[0] != line]
        drift = weights(training) @ (y[~test] / x[~test, 3])
        output["shared"][test] = drift * x[test, 3]
        for name, values in fields.items():
            rule = train(values[~test], y[~test], training)
            output[name][test] = rule(values[test])[:, 0]
    return {k: v - y for k, v in output.items()}


@dataclass(frozen=True)
class PanelDynamics:
    """One-step log-expression changes conditional on the preceding change."""

    axes: tuple
    advance: Transition
    replace: Transition
    bridge: Transition

    def rollout(self, first, second, steps):
        # Target is always the first axis. Missing second target is never read.
        start = np.asarray(first, float)[list(self.axes)]
        now = np.asarray(second, float)[list(self.axes)].copy()
        missing = np.isnan(now[0])
        if (
            not np.isfinite(start).all()
            or np.isinf(now[0])
            or not np.isfinite(now[1:]).all()
        ):
            raise ValueError("Only the second target may be missing")
        result = []
        for _ in range(steps):
            if missing:
                observed = now[1:] - start[1:]
                now[0] = start[0] + self.replace(observed)[0]
                nxt = start + self.bridge(observed)
                missing = False
            else:
                nxt = now + self.advance(now - start)
            result.append(nxt[0])
            start, now = now, nxt
        return np.array(result)


def dynamics(series, axes):
    """Fit each local, linked or generic cycling model separately."""
    groups, increments = [], []
    for i, s in enumerate(series):
        v = np.array([r["rna"] for r in s["visits"] if r["rna"] is not None])
        if len(v) < 3:
            continue
        vel = np.diff(v[:, list(axes)], axis=0)
        for a, b in itertools.pairwise(vel):
            groups.append((s["line"], i))
            increments.append((a, b))
    past, future = map(np.array, zip(*increments, strict=True))
    return PanelDynamics(
        axes,
        train(past, future, groups),
        train(past[:, 1:], past[:, 0], groups),
        train(past[:, 1:], past + future, groups),
    )


@dataclass(frozen=True)
class SignalFilter:
    """A population decay rate with a line-specific level updated at each assay."""

    clock: str
    slope: float

    def __post_init__(self):
        if (
            self.clock not in ("flat", "p", "div")
            or not np.isfinite(self.slope)
            or self.slope > 0
        ):
            raise ValueError("Invalid decay parameters")

    @classmethod
    def calibrate(cls, series, clock):
        if clock == "flat":
            return cls(clock, 0.0)
        groups, estimates = [], []
        for i, s in enumerate(series):
            points = [r for r in s["visits"] if r["assays"][0] is not None]
            if len(points) < 2:
                continue
            t = np.array([r[clock] for r in points], float)
            t -= t.mean()
            if t @ t < 1e-8:
                continue
            y = np.array([r["assays"][0] for r in points])
            if not np.isfinite(y).all() or np.any(y <= 0):
                raise ValueError("Expected positive T/S")
            log_y = np.log(y)
            estimates.append((t @ log_y) / (t @ t))
            groups.append((s["line"], i))
        if not estimates:
            raise ValueError("No independent series to estimate signal loss")
        return cls(clock, min(0.0, float(weights(groups) @ estimates)))

    def forecast(self, history, gap):
        """Extrapolate the clock from the last two observed assay times only."""
        if gap not in range(1, 10):
            raise ValueError("Unsupported passage gap")
        p, div, y = np.asarray(history, float).T
        if (
            len(p) < 2
            or not np.isfinite(history).all()
            or np.any(y <= 0)
            or np.any(np.diff(p) <= 0)
        ):
            raise ValueError("Expected at least two ordered positive T/S readings")
        clock = div if self.clock == "div" else p
        rate = max(0.0, (clock[-1] - clock[-2]) / (p[-1] - p[-2]))
        projected = clock[-1] + gap * rate
        return np.exp(np.mean(np.log(y) + self.slope * (projected - clock)))


PANEL_NAMES = ("shelterin", "polymerase", "repair", "senescence")


def signal_state(visits, gap):
    """Forecast inputs computed strictly from the supplied prefix of one series."""
    profiles = [v for v in visits if v["rna"] is not None]
    if len(profiles) < 2:
        return None
    state = features(visits, 0, gap)
    if state is None:
        return None
    earlier, later = profiles[-2:]
    span = later["p"] - earlier["p"]
    if span <= 0:
        raise ValueError("RNA visits must be ordered")
    delta = (np.asarray(later["rna"]) - np.asarray(earlier["rna"])) / span
    if delta.shape != (5,) or not np.isfinite(delta).all():
        raise ValueError("Expected five RNA scores")
    x = [*state[:12], span, *delta]
    h = [
        (r["p"], r["div"], r["assays"][0]) for r in visits if r["assays"][0] is not None
    ]
    return x, h, (earlier, later)


def windows(series, bounds):
    low, high = bounds
    for i, s in enumerate(series):
        visits = s["visits"]
        for j, v in enumerate(visits):
            if v["assays"][0] is None:
                continue
            target = next(
                (
                    u
                    for u in visits[j + 1 :]
                    if low <= u["p"] - v["p"] <= high and u["assays"][0] is not None
                ),
                None,
            )
            if target is None:
                continue
            state = signal_state(visits[: j + 1], target["p"] - v["p"])
            if state is not None:
                x, h, pair = state
                yield (s["line"], i), x, h, target["assays"][0], pair


def designs(x):
    methods = {
        "own": x[:, :7],
        "history": x[:, :13],
        "cycling": x[:, [*range(13), 17]],
        "linked": x[:, :17],
        "combined": x,
    }
    for k, panel in enumerate(PANEL_NAMES):
        methods["without_" + panel] = np.delete(x[:, :17], 13 + k, axis=1)
    return methods


@dataclass(frozen=True)
class TelomereForecast:
    """Predict the next requested T/S measurement from one history, with refits."""

    bounds: tuple
    decay: SignalFilter
    drift: float
    rules: dict

    @classmethod
    def calibrate(cls, series, bounds):
        if bounds not in ((1, 4), (5, 9)):
            raise ValueError("Choose an evaluated horizon")
        groups, x, h, y, _ = zip(*windows(series, bounds), strict=True)
        x, y = np.asarray(x), np.asarray(y)
        decay = SignalFilter.calibrate(series, "p")
        raw = np.array(
            [decay.forecast(v, gap) for v, gap in zip(h, x[:, 3], strict=True)]
        )
        drift = weights(groups) @ ((y - x[:, 4]) / x[:, 3])
        rules = {}
        for name, values in designs(x).items():
            offset = x[:, 4] if name == "own" else raw
            rules[name] = train(values, y - offset, groups)
        return cls(bounds, decay, drift, rules)

    def predict(self, visits, gap):
        if not visits or any(a["p"] >= b["p"] for a, b in itertools.pairwise(visits)):
            raise ValueError("Expected an ordered series")
        state = signal_state(visits, gap)
        if state is None:
            raise ValueError("Incomplete assay or RNA history")
        return self.from_state(*state[:2])

    def from_state(self, x, history):
        last, gap = x[4], x[3]
        if not self.bounds[0] <= gap <= self.bounds[1]:
            raise ValueError("Gap outside fitted horizon")
        raw = self.decay.forecast(history, gap)
        results = {"last": last, "shared": last + self.drift * gap, "filter": raw}
        for name, values in designs(np.array([x])).items():
            offset = last if name == "own" else raw
            results[name] = offset + self.rules[name](values)[0, 0]
        if not np.isfinite(list(results.values())).all():
            raise ValueError("Invalid forecast")
        return results
