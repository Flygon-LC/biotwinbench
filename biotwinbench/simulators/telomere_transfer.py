"""Scale-free two-visit changes for retrospective telomere and growth forecasts."""

from dataclasses import dataclass

import numpy as np

from .telomere_dynamics import Transition, train, weights


def state(past, gap):
    """Return features from two ordered (passage, telomere, rate) measurements."""
    past = np.asarray(past, float)
    if past.shape not in ((2, 2), (2, 3)):
        raise ValueError("Need two readings with passage, signal and optional rate")
    old, new = past
    if not np.isfinite(past).all() or np.any(past[:, 1:] <= 0):
        raise ValueError("Expected positive, finite measurements")
    elapsed = new[0] - old[0]
    if elapsed not in range(1, 5) or gap not in range(1, 5):
        raise ValueError("Expected passage intervals from one to four")
    return np.r_[elapsed, gap, np.log(new[1:] / old[1:])]


@dataclass(frozen=True)
class RelativeForecast:
    """Single-outcome rule. Absolute calibration of a different assay is not assumed."""

    drift: float
    local: Transition
    linked: Transition

    @classmethod
    def fit(cls, series, reverse=False):
        inputs, targets, groups = [], [], []
        for i, s in enumerate(series):
            if any(
                a["p"] >= b["p"]
                for a, b in zip(s["visits"][:-1], s["visits"][1:], strict=True)
            ):
                raise ValueError("Expected increasing passage numbers")
            rows = []
            for v in s["visits"]:
                level, _, rate = v["assays"]
                if (level or 0) > 0 and (rate or 0) > 0:
                    rows.append(
                        (v["p"], rate, level) if reverse else (v["p"], level, rate)
                    )
            for j, c in enumerate(rows[2:]):
                a, b = rows[j : j + 2]
                gap = c[0] - b[0]
                if max(gap, b[0] - a[0]) > 4:
                    continue
                inputs.append(state((a, b), gap))
                targets.append(np.log(c[1] / b[1]))
                groups.append((s["line"], i))
        if len({g[0] for g in groups}) < 2:
            raise ValueError("Need consecutive measurements from two training lines")
        x, y = np.array(inputs), np.array(targets)
        drift = weights(groups) @ (y / x[:, 1])
        return cls(float(drift), train(x[:, :3], y, groups), train(x, y, groups))

    def log_changes(self, past, gap):
        x = state(past, gap)
        elapsed, _, delta = x[:3]
        out = {
            "repeat": 0.0,
            "midpoint": -delta / 2,
            "trend": delta * gap / elapsed,
            "drift": gap * self.drift,
            "smooth": -delta / 2 + (gap + elapsed / 2) * self.drift,
            "local": float(self.local(x[:3])[0]),
        }
        if len(x) == 4:
            out["linked"] = float(self.linked(x)[0])
        return out

    def predict(self, past, gap):
        return {
            k: float(past[-1][1] * np.exp(v))
            for k, v in self.log_changes(past, gap).items()
        }


@dataclass(frozen=True)
class DonorEnsemble:
    """Reduce dependence on one donor and isolate the growth term."""

    members: tuple[RelativeForecast, ...]

    @classmethod
    def fit(cls, series):
        return cls(
            tuple(
                RelativeForecast.fit([s for s in series if s["line"] != line])
                for line in sorted({s["line"] for s in series})
            )
        )

    def log_changes(self, past, gap):
        estimates = [m.log_changes(past, gap) for m in self.members]
        result = {
            key: float(np.median([v[key] for v in estimates])) for key in estimates[0]
        }
        if "linked" in result:
            slope = np.median([m.linked.matrix[-1, 0] for m in self.members])
            result["smooth_growth"] = result["smooth"] + slope * state(past, gap)[3]
        return result
