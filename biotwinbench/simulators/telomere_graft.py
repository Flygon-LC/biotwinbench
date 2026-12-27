"""Paired telomere displacement for aggregate research comparisons only."""

import numpy as np

from .telomere_recovery import crossfit, inner_loss, path

GAP = 0.60


def displaced(donor, gap=GAP):
    """Constant difference hypothesis, in kb. No elapsed-time extrapolation."""
    return np.asarray(donor, float) - gap


def alternatives(donor, ages, subsets, eligible):
    """Expected squared errors after changing the pair assignment."""
    result = np.empty_like(subsets, dtype=float)
    for i in range(len(ages)):
        peers = eligible[i]
        if i in peers or len(peers) < 5:
            raise ValueError("Need five other pairs")
        closest = peers[np.argsort(abs(ages[peers] - ages[i]), kind="stable")[:5]]
        result[i] = np.mean((displaced(donor[closest]) - subsets[i]) ** 2, axis=0)
    return result


def ridge(x, y, quadratic, split):
    if split is None:
        return crossfit(x, y, quadratic, None)[0]
    out = np.empty_like(y)
    for group in [False, True]:
        train = np.flatnonzero(split != group)
        k = inner_loss(x, y, train, quadratic).argmin()
        out[split == group] = path(x, y, train, split == group, quadratic)[:, k]
    return out


def predict(history, donor, recipient, dnorm, rnorm, split=None):
    """Hide one complete pair or time stratum and refit. Targets never enter X."""
    n = len(donor)
    if (
        any(a.shape != (n, 5) for a in (donor, recipient, dnorm, rnorm))
        or history.shape != (n, 7)
        or not all(
            np.isfinite(a).all() for a in [history, donor, recipient, dnorm, rnorm]
        )
    ):
        raise ValueError("Invalid paired panel")
    if split is not None and (split.shape != (n,) or split.dtype != bool):
        raise ValueError("Invalid split")
    idx = np.arange(n)
    groups = [idx[idx != i] if split is None else idx[split != split[i]] for i in idx]
    ans = {
        "displacement": displaced(donor),
        "same": donor,
        "shared": displaced(donor[:, [0]] + dnorm - dnorm[:, [0]]),
    }
    for name in ["mean", "gap", "regression"]:
        ans[name] = np.empty_like(recipient)
    for i, train in enumerate(groups):
        ans["mean"][i] = recipient[train].mean(0)
        ans["gap"][i] = displaced(donor[i], (donor[train] - recipient[train]).mean(0))
        for j in range(5):
            x = np.column_stack([np.ones(n), donor[:, j]])
            ans["regression"][i, j] = (
                x[i] @ np.linalg.lstsq(x[train], recipient[train, j], rcond=None)[0]
            )
    for j in range(5):
        base = np.column_stack([history, dnorm[:, j], rnorm[:, j]])
        for name, extra in [
            ("age", None),
            ("match", donor[:, j]),
            ("all", donor),
            ("total", donor[:, 0]),
            ("both", donor[:, [0, j]]),
        ]:
            x = base if extra is None else np.column_stack([base, extra])
            for q, suffix in [(False, ""), (True, "2")]:
                key = name + suffix
                if key not in ans:
                    ans[key] = np.empty_like(recipient)
                if j == 0 and name in ("total", "both"):
                    ans[key][:, j] = ans["match" + suffix][:, j]
                else:
                    ans[key][:, j] = ridge(x, recipient[:, j], q, split)
    return {k: p - recipient for k, p in ans.items()}, alternatives(
        donor, history[:, 0], recipient, groups
    )


# Post-score linear control derived from the 75-pair Southern blot report.
# A measurement may regress toward the mean even without length-dependent biology.
GAP_SLOPE = 0.41 * 0.34 / 0.80


def adjusted(donor):
    """Empirical displacement in kb for the three-month Southern blot test."""
    d = np.asarray(donor, float)
    return displaced(d, 0.52 + GAP_SLOPE * (d - 7.4))
