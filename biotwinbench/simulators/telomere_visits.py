"""Grouped one-step transfer of a signal across two measurement channels."""

from dataclasses import dataclass

import numpy as np

from .telomere_tracking import PENALTIES, precision_factor, ridge


@dataclass(frozen=True)
class Visits:
    person: np.ndarray
    step: np.ndarray
    history: np.ndarray
    other: np.ndarray
    reference: np.ndarray
    change: np.ndarray

    def subset(self, keep):
        return Visits(
            *(
                a[keep]
                for a in (
                    self.person,
                    self.step,
                    self.history,
                    self.other,
                    self.reference,
                    self.change,
                )
            )
        )

    def design(self):
        return np.column_stack([self.history, np.eye(4)[self.step]])


def transitions(signals, references, target=0):
    """Person by visit by assay. Only the label sees the next time point."""
    if (
        signals.shape != references.shape
        or signals.ndim != 3
        or signals.shape[1:] != (5, 2)
        or target not in (0, 1)
    ):
        raise ValueError("Expected two measurements over five visits")
    data = []
    for i in range(len(signals)):
        y = signals[i, :, target]
        for t in range(4):
            second = signals[i, t, 1 - target]
            ref = references[i, t, 1 - target]
            if not np.isfinite([y[0], y[t], y[t + 1], second, ref]).all():
                continue
            data.append(
                (
                    i,
                    t,
                    [y[t], y[0], np.nanmean(y[: t + 1])],
                    second,
                    ref,
                    y[t + 1] - y[t],
                )
            )
    if not data:
        raise ValueError("No complete transitions")
    return Visits(*(np.asarray(a) for a in zip(*data, strict=True)))


def tuned(train, test, y, groups, quadratic=False):
    """Choose a penalty on complete people. No outer labels are accepted."""
    if len(np.unique(groups)) < 2:
        raise ValueError("Need at least two training people")
    loss = []
    for who in np.unique(groups):
        held = groups == who
        predictions = ridge(train[~held], y[~held], train[held], PENALTIES, quadratic)
        loss.append(np.mean((predictions - y[held, None]) ** 2, axis=0))
    penalty = PENALTIES[np.argmin(np.mean(loss, axis=0))]
    return ridge(train, y, test, [penalty], quadratic)[:, 0]


def forecast(panel, who, rho, *, controls=True):
    """Predict one person's consecutive changes with other people as calibration."""
    tr = panel.person != who
    if not (~tr).any() or len(np.unique(panel.person[tr])) < 2:
        raise ValueError("Invalid split")
    if not np.isfinite(rho) or abs(rho) > 1:
        raise ValueError("Invalid correlation")
    x = panel.design()
    y = panel.change[tr]
    groups = panel.person[tr]
    n = len(y)
    smoother = ridge(np.broadcast_to(x[tr], (n, n, x.shape[1])), np.eye(n), x, [0.1])[
        :, :, 0
    ].T
    fitted = smoother @ y
    sigma = np.sqrt(np.mean((y - fitted[tr]) ** 2))
    residual = panel.other - smoother @ panel.other[tr]
    den = np.sqrt(np.mean(residual[tr] ** 2))
    z = residual[~tr] / den if den > 1e-10 else np.zeros((~tr).sum())
    guarded = z * np.array(
        [precision_factor(smoother, tr, i) for i in np.flatnonzero(~tr)]
    )
    base = fitted[~tr]
    increment = sigma * rho * guarded
    out = {"base": base, "linked": base + increment}
    if controls:
        out.update(
            raw=base + sigma * rho * z,
            capped=base + sigma * rho * np.clip(guarded, -2, 2),
            opposite=base - increment,
            repeat=np.zeros_like(base),
            history=panel.history[~tr, 2] - panel.history[~tr, 0],
            phase=np.array([y[panel.step[tr] == t].mean() for t in panel.step[~tr]]),
        )
        for k, a in [
            ("local", x),
            ("joint", np.c_[x, panel.other]),
            ("reference", np.c_[x, panel.reference]),
        ]:
            for quad in [False] if k == "reference" else [False, True]:
                out[k + ("2" if quad else "")] = tuned(a[tr], a[~tr], y, groups, quad)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Incomplete estimates")
    return out


def innovations(signals, references, target=0):
    """Keep each person's departures from their running means. Label is next minus mean."""
    p = transitions(signals, references, target)

    def shift(values):
        x = values[:, :, 1 - target]
        return np.array(
            [
                x[i, j] - np.nanmean(x[i, : j + 1])
                for i, j in zip(p.person, p.step, strict=True)
            ]
        )

    own = p.history[:, 0] - p.history[:, 2]
    return Visits(
        p.person,
        p.step,
        own[:, None],
        shift(signals),
        shift(references),
        p.change + own,
    )


def shrink(x, y, test):
    """No-intercept standardized ridge predictions for all penalty settings."""
    rms = np.sqrt(np.mean(x * x, axis=0))
    rms[rms < 1e-12] = np.inf
    z = x / rms
    mats = z.T @ z + len(y) * PENALTIES[:, None, None] * np.eye(x.shape[1])
    return (test / rms) @ np.linalg.solve(mats, (z.T @ y)[None, :, None])[:, :, 0].T


def update(panel, who, rho):
    """Predict departures from a running average, using complete training people."""
    tr = (panel.person != who) & (panel.step > 0)
    held = panel.person == who
    groups = np.unique(panel.person[tr])
    if not np.isfinite(rho) or abs(rho) > 1:
        raise ValueError("Invalid correlation")
    if len(groups) < 2 or not held.any():
        raise ValueError("Invalid groups")
    y = panel.change[tr]

    def rms(a):
        return np.sqrt(np.mean(a**2))

    def extra(source, err):
        sd = rms(source[tr])
        return (
            rho * rms(err) * source[held] / sd if sd > 1e-12 else np.zeros(held.sum())
        )

    out = {
        "mean": np.zeros(held.sum()),
        "plus": extra(panel.other, y),
        "technical": extra(panel.reference, y),
    }
    for k, x in [
        ("own", panel.history),
        ("both", np.c_[panel.history, panel.other]),
        ("nuisance", np.c_[panel.history, panel.reference]),
        ("all", np.c_[panel.history, panel.reference, panel.other]),
    ]:
        losses = []
        for g in groups:
            a = tr & (panel.person != g)
            b = tr & (panel.person == g)
            predictions = shrink(x[a], panel.change[a], x[b])
            losses.append(np.mean((predictions - panel.change[b, None]) ** 2, 0))
        index = np.argmin(np.mean(losses, 0))
        fit = shrink(x[tr], y, x)[:, index]
        out[k] = fit[held]
        if k in ["own", "nuisance"]:
            out[k + "_plus"] = out[k] + extra(panel.other, y - fit[tr])
    return out
