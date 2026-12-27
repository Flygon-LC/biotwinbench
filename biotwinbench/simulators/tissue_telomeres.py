"""Estimate a missing log relative telomere signal from a paired donor state.

Only the cross-tissue slope is borrowed. The target tissue requires calibration
in other donors. No time evolution or individual health inference is implied.
"""

from dataclasses import dataclass

import numpy as np

TARGETS = ("colon", "pancreas", "lung", "esophagus", "stomach")
SITES = TARGETS + ("blood", "leg", "suprapubic")
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
DIRECT = ("direct_blood", "direct_skin", "direct_pair", "quadratic")
SHARED = ("blood", "skin", "pair")


@dataclass(frozen=True)
class Donor:
    decade: int
    sex: int
    hardy: str
    # Site -> (assay container, log relative signal)
    readings: dict[str, tuple[str, float]]

    def skin(self):
        return "leg" if "leg" in self.readings else "suprapubic"

    def eligible(self, target, distinct=False):
        r = self.readings
        if not {target, "blood", self.skin()} <= r.keys():
            return False
        if distinct and r["blood"][0] == r[self.skin()][0]:
            return False
        return all(r[target][0] != r[k][0] for k in SITES[5:] if k in r)


def features(person):
    return [
        1.0,
        person.decade - 5,
        person.sex - 1,
        *(float(person.hardy == h) for h in ("1", "2", "3", "4", "")),
    ]


@dataclass
class Calibration:
    effects: dict
    offsets: dict
    scales: dict

    @classmethod
    def fit(cls, people, plates=True, sites=SITES):
        containers = (
            sorted({p for d in people for p, _ in d.readings.values()})
            if plates
            else []
        )
        width = len(features(people[0]))
        start = width * len(sites)
        lookup = {p: start + j for j, p in enumerate(containers)}
        rows = [(d, k, p, v) for d in people for k, (p, v) in d.readings.items()]
        x = np.zeros((len(rows), start + len(lookup)))
        y = np.array([v for *_, v in rows])
        for i, (d, k, p, _) in enumerate(rows):
            j = sites.index(k) * width
            x[i, j : j + width] = features(d)
            if plates:
                x[i, lookup[p]] = 1.0
        # Tiny numerical regularizer for empty Hardy categories.
        b = np.linalg.solve(
            x.T @ x + np.diag([1e-9] * start + [10.0] * len(lookup)), x.T @ y
        )
        effects = dict(zip(sites, b[:start].reshape(len(sites), width), strict=True))
        err = y - x @ b
        scales = {
            k: np.std(
                [e for e, (_, site, _, _) in zip(err, rows, strict=True) if site == k]
            )
            for k in sites
        }
        if not all(np.isfinite(s) and s > 1e-8 for s in scales.values()):
            raise ValueError("missing tissue variation")
        return cls(effects, {p: b[j] for p, j in lookup.items()}, scales)

    def baseline(self, d, k):
        return self.effects[k] @ features(d) + self.offsets.get(d.readings[k][0], 0.0)

    def residual(self, d, k):
        return (d.readings[k][1] - self.baseline(d, k)) / self.scales[k]

    def inputs(self, d):
        return [self.residual(d, "blood"), self.residual(d, d.skin())]


def design(x, name):
    if name == "direct_blood":
        return x[:, :1]
    if name == "direct_skin":
        return x[:, 1:]
    if name == "direct_pair":
        return x
    if name != "quadratic":
        raise ValueError(name)
    return np.column_stack([x, x**2, x[:, 0] * x[:, 1]])


def direct_fit(x, y, name):
    """Each row maps [intercept, features...] to a standardized target residual."""
    a = design(x, name)
    center = a.mean(axis=0)
    a = a - center
    w = np.stack(
        [
            np.linalg.solve(
                a.T @ a + np.eye(a.shape[1]) * len(y) * p, a.T @ (y - y.mean())
            )
            for p in PENALTIES
        ]
    )
    return np.column_stack([y.mean() - w @ center, w])


def state(x):
    return np.column_stack([x, x.mean(axis=1)])


def transfer(cal, people, target, distinct=False):
    cross = np.zeros(3)
    denom = np.zeros(3)
    for d in people:
        others = [k for k in TARGETS if k != target and d.eligible(k, distinct)]
        if others:
            z = state(np.array([cal.inputs(d)]))[0]
            cross += z * np.mean([cal.residual(d, k) for k in others])
            denom += z**2
    if np.any(denom <= 0):
        raise ValueError("missing state variation")
    return cross / denom


def aligned(cal, people, target, distinct):
    cohort = [d for d in people if d.eligible(target, distinct)]
    x = np.array([cal.inputs(d) for d in cohort]).reshape(-1, 2)
    y = np.array([cal.residual(d, target) for d in cohort])
    return x, y


@dataclass
class TissueModel:
    calibration: Calibration
    slopes: dict
    direct: dict

    @classmethod
    def fit(cls, people, folds, plates=True, distinct=False):
        losses = {
            (k, name): np.zeros(len(PENALTIES)) for k in TARGETS for name in DIRECT
        }
        for fold in range(5):
            train = [d for d, f in zip(people, folds, strict=True) if f != fold]
            val = [d for d, f in zip(people, folds, strict=True) if f == fold]
            cal = Calibration.fit(train, plates)
            for k in TARGETS:
                x, y = aligned(cal, train, k, distinct)
                xt, yt = aligned(cal, val, k, distinct)
                for name in DIRECT:
                    b = direct_fit(x, y, name)
                    pred = design(xt, name) @ b[:, 1:].T + b[:, 0]
                    losses[k, name] += ((pred - yt[:, None]) ** 2).sum(
                        axis=0
                    ) * cal.scales[k] ** 2
        cal = Calibration.fit(people, plates)
        slopes = {}
        direct = {}
        for k in TARGETS:
            slopes[k] = transfer(cal, people, k, distinct)
            x, y = aligned(cal, people, k, distinct)
            for name in DIRECT:
                direct[k, name] = direct_fit(x, y, name)[losses[k, name].argmin()]
        return cls(cal, slopes, direct)

    def predict(self, d, target):
        """Uses the target's container label only. The target value may be NaN."""
        c = self.calibration
        mu = c.baseline(d, target)
        sd = c.scales[target]
        x = np.array([c.inputs(d)])
        out = {"nuisance": mu}
        out.update(
            zip(SHARED, mu + sd * self.slopes[target] * state(x)[0], strict=True)
        )
        for name in DIRECT:
            b = self.direct[target, name]
            out[name] = mu + sd * (b[0] + design(x, name)[0] @ b[1:])
        return out


def sources_for(d, target, targets=TARGETS, exclude_brain=False):
    """Select at most one internal source per distinct assay container."""
    if target not in d.readings:
        return ()
    seen = {d.readings[target][0]}
    source = []
    for k in targets:
        if exclude_brain and {k, target} == {"cerebellum", "hippocampus"}:
            continue
        if k in d.readings and d.readings[k][0] not in seen:
            seen.add(d.readings[k][0])
            source.append(k)
    return tuple(source) if len(source) >= 2 else ()


def pooled_correlation(c, train):
    """Donor-equal pair correlation, excluding same-container pairs."""
    from itertools import combinations

    moments = []
    for d in train:
        pairs = [
            (c.residual(d, a), c.residual(d, b))
            for a, b in combinations(TARGETS, 2)
            if a in d.readings
            and b in d.readings
            and d.readings[a][0] != d.readings[b][0]
        ]
        if pairs:
            x, y = np.asarray(pairs).T
            moments.append(
                [np.mean(x * y), np.mean((x * x + y * y) / 2), np.mean((x + y) / 2)]
            )
    xy, xx, m = np.mean(moments, axis=0)
    return float(np.clip((xy - m * m) / (xx - m * m), 0, 0.95))


def conditional_weight(rho, count):
    """One common donor factor and exchangeable tissue-specific noise."""
    if not 0 <= rho <= 0.95 or count < 1:
        raise ValueError("invalid correlation or source count")
    return rho / (1 + (count - 1) * rho)


def internal_signal(c, d, target, rho, targets=TARGETS, exclude_brain=False):
    src = sources_for(d, target, targets, exclude_brain)
    return c.baseline(d, target) + c.scales[target] * conditional_weight(
        rho, len(src)
    ) * sum(c.residual(d, k) for k in src)


def source_weight(matrix):
    """Recover the donor weight using correlations among observed sources alone."""
    r = np.asarray(matrix)
    n = len(r)
    if (
        n < 2
        or r.shape != (n, n)
        or not np.isfinite(r).all()
        or not np.allclose(r, r.T)
        or not np.allclose(np.diag(r), 1.0)
        or np.any(np.abs(r) > 1.000001)
    ):
        raise ValueError("expected a source correlation matrix")
    return conditional_weight(
        float(np.clip(np.mean(r[np.triu_indices(n, 1)]), 0, 0.95)), n
    )
