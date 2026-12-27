"""Retrospective ordering of outcomes with entire assay batches held out."""

from dataclasses import dataclass, replace

import numpy as np

from .telomere_lung import NoComparisons, Pairs, relative


@dataclass(frozen=True)
class Cohort:
    time: np.ndarray
    status: np.ndarray
    batch: np.ndarray
    clinical: np.ndarray
    tumor: np.ndarray
    nearby: np.ndarray
    ratio: np.ndarray

    def __post_init__(self):
        n = len(self.time)
        vectors = (
            self.time,
            self.status,
            self.batch,
            self.tumor,
            self.nearby,
            self.ratio,
        )
        if (
            not n
            or any(a.shape != (n,) for a in vectors)
            or not np.isfinite(vectors).all()
            or self.clinical.ndim != 2
            or self.clinical.shape[0] != n
            or not np.isfinite(self.clinical).all()
            or min(self.time) <= 0
            or not np.isin(self.status, [0, 1]).all()
            or min(self.ratio) <= 0
        ):
            raise ValueError("Invalid cohort")

    def select(self, mask):
        return Cohort(*(a[mask] for a in vars(self).values()))

    def recompute(self, nearby=None):
        if nearby is None:
            nearby = self.nearby
        return replace(self, nearby=nearby, ratio=np.exp(self.tumor - nearby))

    def permute(self, rng):
        v = self.nearby.copy()
        for g in np.unique(self.batch):
            use = self.batch == g
            v[use] = rng.permutation(v[use])
        return self.recompute(v)


def solve(d, train, w, start, penalty):
    """Predict in the same orientation as the supplied design differences."""
    a = d[train]
    z = w[train]
    if not len(z):
        raise NoComparisons("Empty training set")
    gram = a.T @ (a * z[:, None])
    gram.flat[:: len(gram) + 1] += penalty * z.sum()
    b = a.T @ (z * (1 - start[train]))
    return np.clip(start + d @ np.linalg.solve(gram, b), 0, 1)


class Holdout:
    def __init__(self, a, end=60, across=False):
        self.a = a
        self.groups, self.index = np.unique(a.batch, return_inverse=True)
        p = Pairs(a.time, a.status, np.ones(len(a.time)), end)
        mask = np.ones(len(p.i), bool) if across else a.batch[p.i] == a.batch[p.j]
        self.i, self.j = p.i[mask], p.j[mask]
        if not len(self.i):
            raise NoComparisons("No eligible pairs")
        self.g = self.index[self.i]
        h = self.index[self.j]
        self.splits = []
        for group in np.unique(np.sort(np.c_[self.g, h], axis=1), axis=0):
            keep = ~np.isin(self.index, group)
            train = keep[self.i] & keep[self.j]
            test = (
                (~keep[self.i])
                & (~keep[self.j])
                & ((self.g == h) == (group[0] == group[1]))
            )
            self.splits.append((keep, train, test))
        self.across = across

    def predictions(self, copies=None, penalty=0.1, detailed=False, short=False):
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("Invalid penalty")
        a, i, j = self.a, self.i, self.j
        if copies is None:
            copies = np.ones(len(self.groups))
        if (
            copies.shape != self.groups.shape
            or not np.isfinite(copies).all()
            or min(copies) < 0
            or np.any(copies != np.floor(copies))
            or (self.across and np.any(copies != 1))
        ):
            raise ValueError("Invalid plate counts")
        person = copies[self.index]
        w = person[i]
        if not w.sum():
            raise NoComparisons("Empty test set")
        base = np.full(len(w), 0.5)
        pred = {"flat": base}
        x = a.clinical
        u, v = a.tumor, a.nearby
        designs = {"clinical": x, "tumor": np.c_[x, u], "joint": np.c_[x, u, v]}
        if not short:
            designs.update(
                nearby=np.c_[x, v],
                product=np.c_[x, u, v, (u - np.log(0.5)) * (v - np.log(0.5))],
                continuous=np.c_[x, np.log(a.ratio)],
            )
        delta = {k: z[i] - z[j] for k, z in designs.items()}
        for keep, train, test in self.splits:
            if not (w[test] > 0).any():
                continue
            train = train & (w > 0)
            if not train.any():
                raise NoComparisons("No remaining pairs")
            values = a.ratio[keep]
            cut = np.average(values, weights=person[keep])
            binary = (a.ratio > cut).astype(float)

            def record(name, y, test=test):
                if name not in pred:
                    pred[name] = base.copy()
                pred[name][test] = y[test]

            for k, d in delta.items():
                record(k, solve(d, train, w, base, penalty))
            if not short:
                d = np.c_[delta["clinical"], binary[i] - binary[j]]
                record("binary", solve(d, train, w, base, penalty))
            rules = {"linked": (cut, 1.746)}
            if detailed:
                rules.update(
                    literal=(3.97, 1.746),
                    median=(
                        np.median(np.repeat(values, person[keep].astype(int))),
                        1.746,
                    ),
                    parity=(1, 1.746),
                    weak=(cut, 1.046),
                    strong=(cut, 2.913),
                    reverse=(cut, 1 / 1.746),
                )
            for k, (threshold, hr) in rules.items():
                q = (a.ratio > threshold).astype(float)
                prior = relative(q, i, j, hr)
                record(k, solve(delta["clinical"], train, w, prior, penalty))
                if k == "linked":
                    record("external", prior)
        return pred, w / w.sum()

    def evaluate(self, **kw):
        pred, w = self.predictions(**kw)
        return {
            k: {
                "error": w @ ((1 - v) ** 2),
                "ordering": w @ ((v > 0.5 + 1e-10) + 0.5 * (abs(v - 0.5) <= 1e-10)),
            }
            for k, v in pred.items()
        }


def source_slope(rows, counts):
    """Fit an ordering slope using only source participants and observed outcomes."""
    mask = counts > 0
    t, y, x = rows[mask].T
    if not np.isfinite(x).all() or min(x) <= 0:
        raise ValueError("Invalid source reading")
    pairs = Pairs(t, y, counts[mask], 60)
    delta = np.log(x[pairs.i]) - np.log(x[pairs.j])
    return 0.5 * (pairs.mass @ delta) / (pairs.mass @ (delta * delta) + 0.1)


def host_scores(h, ct, slope, copies=None, penalty=0.1, quick=False):
    """Use source coefficient as prior. Fit destination clinical residuals by plate."""
    if (
        not np.isfinite(slope)
        or ct.shape != (len(h.a.time), 2)
        or not np.isfinite(ct).all()
        or penalty <= 0
    ):
        raise ValueError("Invalid transfer")
    a, i, j = h.a, h.i, h.j
    w = np.ones(len(i)) if copies is None else copies[h.g]
    if w.sum() <= 0:
        raise NoComparisons("Empty resample")
    x = a.clinical
    base = np.full(len(w), 0.5)
    d = x[i] - x[j]
    v = a.nearby[i] - a.nearby[j]
    u = a.tumor[i] - a.tumor[j]
    contrast = ct[i] - ct[j]
    offset = base + v * slope
    designs = {
        "clinical": (d, base),
        "source": (d, offset),
        "nearby": (np.c_[d, v], base),
    }
    if not quick:
        designs.update(
            reverse=(d, base - v * slope),
            on_tumor=(d, base + u * slope),
            tumor=(np.c_[d, u], base),
            reference=(np.c_[d, contrast[:, 1]], base),
            telomere=(np.c_[d, contrast[:, 0]], base),
            free=(np.c_[d, contrast], base),
            difference=(np.c_[d, contrast[:, 1] - contrast[:, 0]], base),
        )
    pred = {"alone": offset.clip(0, 1), "flat": base}
    for k, (features, prior) in designs.items():
        result = base.copy()
        for _, train, test in h.splits:
            if (w[test] > 0).any():
                result[test] = solve(features, train & (w > 0), w, prior, penalty)[test]
        pred[k] = result
    if (
        not quick
        and not h.across
        # Source Ct rounding changes the log contrast by up to 9.8e-9.
        and not np.allclose(pred["difference"], pred["nearby"], rtol=0, atol=1e-7)
    ):
        raise ValueError("Within-plate contrast mismatch")
    mass = w / w.sum()
    return {
        k: {
            "error": mass @ ((1 - v) ** 2),
            "ordering": mass @ ((v > 0.5 + 1e-10) + 0.5 * (abs(v - 0.5) <= 1e-10)),
        }
        for k, v in pred.items()
    }


class RiskSets:
    """Stratified Cox partial likelihood. One risk set per death, including ties."""

    def __init__(self, a, ct):
        self.groups, self.index = np.unique(a.batch, return_inverse=True)
        risk = (a.batch[:, None] == a.batch) & (a.time[:, None] <= a.time)
        self.event = np.flatnonzero(
            (risk.sum(1) > 1) & (a.status == 1) & (a.time <= 60)
        )
        if not len(self.event):
            raise NoComparisons("No comparable deaths")
        self.plates = self.index[self.event]
        self.risk = risk[self.event]
        self.ratio = a.ratio
        x = a.clinical
        self.design = {
            "clinical": x,
            "nearby": np.c_[x, a.nearby],
            "tumor": np.c_[x, a.tumor],
            "joint": np.c_[x, a.tumor, a.nearby],
            "continuous": np.c_[x, np.log(a.ratio)],
            "linked": x,
            "telomere": np.c_[x, ct[:, 0]],
            "reference": np.c_[x, ct[:, 1]],
        }

    def terms(self, score):
        z = np.where(self.risk, score, -np.inf)
        peak = z.max(1)
        rates = np.exp(z - peak[:, None])
        sums = rates.sum(1)
        return peak + np.log(sums / self.risk.sum(1)) - score[self.event], rates / sums[
            :, None
        ]

    def fit(self, k, counts, penalty):
        weight = counts[self.plates].astype(float)
        if weight.sum() <= 0:
            raise NoComparisons("No training events")
        weight /= weight.sum()
        x = self.design[k]
        intercept = np.zeros(len(x))
        if k == "linked":
            cutoff = np.average(self.ratio, weights=counts[self.index])
            intercept = np.log(1.746) * (self.ratio > cutoff)
        b = np.zeros(x.shape[1])
        for _ in range(60):
            loss, p = self.terms(intercept + x @ b)
            mean = p @ x
            grad = weight @ (mean - x[self.event]) + penalty * b
            if np.max(abs(grad)) < 1e-8:
                return loss, b
            hess = (
                (x.T * (weight @ p)) @ x
                - (mean.T * weight) @ mean
                + penalty * np.eye(len(b))
            )
            step = np.linalg.solve(hess, grad)
            value = weight @ loss + penalty * 0.5 * (b @ b)
            for _ in range(40):
                v = b - step
                test = self.terms(intercept + x @ v)[0]
                if weight @ test + penalty * 0.5 * (v @ v) <= value + 1e-14:
                    break
                step *= 0.5
            else:
                raise ValueError("No improving step")
            b = v
        raise ValueError("Did not converge")

    def tune(self, k, counts):
        def error(penalty):
            total = 0
            for g in np.unique(self.plates):
                if not counts[g]:
                    continue
                train = counts.copy()
                train[g] = 0
                total += (
                    counts[g] * self.fit(k, train, penalty)[0][self.plates == g].sum()
                )
            return total

        return min([0.01, 0.1, 1.0], key=error)

    def score(self, counts=None, tune=False):
        if counts is None:
            counts = np.ones(len(self.groups))
        use = np.unique(self.plates[counts[self.plates] > 0])
        if len(use) < 2:
            raise NoComparisons("Not enough training plates")
        events, plates, slopes = {}, {}, []
        for k in self.design:
            loss = np.zeros(len(self.event))
            equal = []
            for g in use:
                train = counts.copy()
                train[g] = 0
                penalty = self.tune(k, train) if tune else 0.1
                est, b = self.fit(k, train, penalty)
                j = self.plates == g
                loss[j] = est[j]
                equal.append(est[j].mean())
                if k == "nearby":
                    slopes.append(b[-1])
            events[k] = np.average(loss, weights=counts[self.plates])
            plates[k] = np.average(equal, weights=counts[use])
        return {
            "event": events,
            "plate": plates,
            "slope_range": [min(slopes), max(slopes)],
        }
