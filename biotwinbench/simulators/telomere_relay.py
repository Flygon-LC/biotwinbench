"""Pair-held-out source matching. All simulator inputs are public research readings.

Float arrays have leading replicate, then person, then feature axes. No test
outcome enters calibration, including when a person appears multiple times.
"""

from itertools import product

import numpy as np

SLOPE = 0.80
REPS = 4000


def counts(n, rng, size=REPS):
    """Condition the pairs bootstrap on at least three different people."""
    if n < 3 or size < 1:
        raise ValueError("Need three people and a positive replicate count")
    a = rng.multinomial(n, np.full(n, 1 / n), size=size)
    while (bad := (a > 0).sum(1) < 3).any():
        a[bad] = rng.multinomial(n, np.full(n, 1 / n), size=int(bad.sum()))
    return a


class Folds:
    """Fit training-only maps for every held-out unit in a batch."""

    def __init__(self, weights):
        w = np.atleast_2d(np.asarray(weights, float))
        if (
            w.ndim != 2
            or not np.isfinite(w).all()
            or (w < 0).any()
            or ((w > 0).sum(1) < 2).any()
        ):
            raise ValueError("Invalid person counts")
        self.freq = w / w.sum(axis=1, keepdims=True)
        self.train = w[:, None, :] * (1 - np.eye(w.shape[1]))
        self.mass = self.train.sum(2)
        self.prob = self.train / self.mass[:, :, None]

    def average(self, y):
        return np.einsum("bij,bj->bi", self.prob, y)

    def centered(self, y):
        return y[:, None, :] - self.average(y)[:, :, None]

    def scale(self, z):
        return np.sqrt(np.einsum("bij,bij,bij->bi", self.prob, z, z))

    def error(self, y, pred):
        return np.sqrt((self.freq * (pred - y) ** 2).sum(1))

    def fit(self, y, *cols, penalty=1.0, residuals=False):
        """Weighted standardized ridge. Return train residuals only if needed."""
        x = np.stack(np.broadcast_arrays(*cols), axis=-1)
        cx = x[:, None, :, :] - np.einsum("bij,bjp->bip", self.prob, x)[:, :, None, :]
        scale = np.sqrt(np.einsum("bij,bijp,bijp->bip", self.prob, cx, cx))
        z = cx / np.where(scale > 1e-12, scale, np.inf)[:, :, None, :]
        weighted = z.swapaxes(-1, -2) * self.train[:, :, None, :]
        gram = weighted @ z
        rhs = weighted @ self.centered(y)[:, :, :, None]
        if penalty == 0:
            beta = np.linalg.pinv(gram, hermitian=True) @ rhs
        else:
            beta = np.linalg.solve(gram + penalty * np.eye(len(cols)), rhs)
        pred = self.average(y) + np.einsum("biip,bip->bi", z, beta[..., 0])
        if residuals:
            return pred, self.centered(y) - (z @ beta)[..., 0]
        return pred

    def transfer(self, d, y, *controls):
        """Scale a donor residual by training SDs and a fixed external slope."""
        if controls:
            d0, dc = self.fit(d, *controls, residuals=True)
            y0, yc = self.fit(y, *controls, residuals=True)
        else:
            d0, dc = self.average(d), self.centered(d)
            y0, yc = self.average(y), self.centered(y)
        sd = self.scale(dc)
        shift = (d - d0) * self.scale(yc) / np.where(sd > 1e-12, sd, np.inf)
        return y0 + SLOPE * shift, y0 + shift


def gain(old, new):
    if np.any(old <= 0):
        raise ValueError("Undefined relative gain")
    return 100 * (1 - new / old)


def span(x):
    return np.quantile(x, [0.025, 0.50, 0.975]).tolist()


def cord_errors(data, dose, weights, small=False):
    """Each replicate has D, O, target and optionally day 28 as last column."""
    a = np.asarray(data, float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[-1] not in (3, 4) or not np.isfinite(a).all():
        raise ValueError("Incomplete comparison")
    dose = np.asarray(dose)
    if dose.shape != (a.shape[1],) or not np.isin(dose, [-1, 1]).all():
        raise ValueError("Invalid dose marker")
    d, o, y, *early = a.transpose(2, 0, 1)
    f = Folds(weights)
    sign = (d - o) / 2
    inputs = [(d + o) / 2, abs(d - o), *early]
    pred = {"unordered": f.fit(y, *inputs), "role": f.fit(y, *inputs, sign)}
    if not small:
        pred.update(
            mean=f.average(y),
            dose=f.fit(y, *inputs, dose * sign),
            dominant=f.fit(y, d, *early),
            other=f.fit(y, o, *early),
            subtract=d - 0.60,
            offset=d + f.average(y - d),
        )
        if early:
            pred.update(earlier=f.fit(y, *early), copy=early[0])
    return {k: f.error(y, p) for k, p in pred.items()}


def cord_test(data, dose, seed):
    n = len(data)
    if not 6 <= n <= 12:
        raise ValueError("Small panel required for exact enumeration")
    rng = np.random.default_rng(seed)
    w = np.ones(n)

    def compare(a, weights):
        e = cord_errors(a, dose, weights, small=True)
        return gain(e["unordered"], e["role"])

    obs = {k: v.item() for k, v in cord_errors(data, dose, w).items()}
    delta = gain(obs["unordered"], obs["role"])
    signs = np.array(list(product([False, True], repeat=n)))
    swaps = np.broadcast_to(data, (len(signs), *data.shape)).copy()
    swaps[:, :, :2] = np.where(signs[:, :, None], data[:, 1::-1], data[:, :2])
    null = compare(swaps, w)
    tail = int(np.count_nonzero(null >= delta - 1e-9))
    omit = compare(data, 1 - np.eye(n))
    boot = compare(data, counts(n, rng))
    jitter = compare(data + rng.uniform(-0.10, 0.10, (REPS, *data.shape)), w)
    free = ["mean", "dose", "unordered"] + (
        ["earlier", "copy"] if data.shape[1] == 4 else []
    )
    best = min(free, key=obs.get)
    return {
        "n": n,
        "rmse": obs,
        "gain": delta,
        "bootstrap": span(boot),
        "jitter": span(jitter),
        "omit": [omit.min(), omit.max()],
        "ties_or_better": tail,
        "assignments": len(null),
        "swap_p": tail / len(null),
        "null": span(null),
        "best_free": best,
        "passed": bool(
            delta >= 10
            and span(boot)[0] > 0
            and tail <= 0.05 * len(null)
            and omit.min() > 0
            and obs["role"] < obs[best]
        ),
    }


def matches(a, w, small=False):
    """First two columns are donor and recipient. Optional five controls."""
    d, y, *cov = a.T[:, None, :]
    f = Folds(w)
    rule, unit = f.transfer(d, y)
    pred = {"rule": rule, "mean": f.average(y), "line": f.fit(y, d, penalty=0)}
    if not small:
        pred.update(unit=unit, quadratic=f.fit(y, d, d * d, penalty=0))
    if cov:
        pred.update(
            demographics=f.fit(y, *cov),
            joint=f.fit(y, *cov, d),
            residual=f.transfer(d, y, *cov)[0],
        )
        if not small:
            pred.update(
                donor_age=f.fit(y, cov[0]),
                recipient_age=f.fit(y, cov[1]),
                ages_time=f.fit(y, *cov[:3]),
            )
    return {k: f.error(y, p) for k, p in pred.items()}


def near_swap(a):
    """Exchange donor readings (keeping demographics fixed) in age-adjacent pairs."""
    order = np.argsort(a[:, 2], kind="stable")
    if len(a) % 2 or len(a) > 30:
        raise ValueError("Even sample of up to 30 required")
    left, right = order[::2], order[1::2]
    d, y, *cov = a.T[:, None, :]
    f = Folds(np.ones(len(a)))
    original = f.error(y, f.fit(y, *cov, d))[0]
    total = 2 ** len(left)
    tail = 0
    for i in range(0, total, 128):
        idx = np.arange(i, min(i + 128, total))[:, None]
        change = (idx >> np.arange(len(left))) % 2 == 1
        x = np.repeat(d, len(idx), axis=0)
        x[:, left] = np.where(change, d[:, right], d[:, left])
        x[:, right] = np.where(change, d[:, left], d[:, right])
        err = f.error(y, f.fit(y, *cov, x))
        tail += int((err <= original + 1e-10).sum())
    gaps = a[right, 2] - a[left, 2]
    return {
        "ties_or_better": tail,
        "assignments": total,
        "swap_p": tail / total,
        "median_gap": np.median(gaps),
        "max_gap": gaps.max(),
    }


def matching_test(a, seed):
    a = np.asarray(a, float)
    if (
        a.ndim != 2
        or a.shape[1] not in (2, 7)
        or len(a) < 6
        or not np.isfinite(a).all()
        or a[:, :2].min() <= 0
    ):
        raise ValueError("Expected complete positive measurements")
    n = len(a)
    r = np.corrcoef(a.T[:2])[0, 1]
    obs = {k: v.item() for k, v in matches(a, np.ones(n)).items()}
    res = {
        "n": n,
        "rmse": obs,
        "r": r,
        "means": a[:, :2].mean(0).tolist(),
        "shorter": int((a[:, 1] < a[:, 0]).sum()),
    }
    comps = [("mean", "rule"), ("line", "rule")]
    if a.shape[1] > 2:
        res["swaps"] = near_swap(a)
        comps += [("demographics", k) for k in ["joint", "rule", "residual"]] + [
            ("joint", "residual")
        ]

    def comparisons(w):
        results = matches(a, w, True)
        return np.stack([gain(results[k], results[v]) for k, v in comps], axis=1)

    omit = comparisons(1 - np.eye(n))
    bs = counts(n, np.random.default_rng(seed))
    boot = np.concatenate([comparisons(batch) for batch in np.array_split(bs, 50)])
    res["changes"] = {
        f"{v}_vs_{k}": {
            "gain": gain(obs[k], obs[v]),
            "bootstrap": span(boot[:, i]),
            "omit": [omit[:, i].min(), omit[:, i].max()],
        }
        for i, (k, v) in enumerate(comps)
    }
    if "swaps" in res:
        c = res["changes"]["residual_vs_demographics"]
        res["passed"] = bool(
            c["gain"] >= 10
            and c["bootstrap"][0] > 0
            and c["omit"][0] > 0
            and res["swaps"]["swap_p"] <= 0.05
        )
    return res


# A secondary, population-level question. The earlier study supplies the
# relative displacement only, and the new sample supplies measurement units.
HALF = 0.52 / (7.40 + 6.88)


def pava(y, weight):
    """Weighted least squares projection on the cone of decreasing sequences."""
    stack = []
    for i, (v, w) in enumerate(zip(y, weight, strict=True)):
        if not w > 0:
            raise ValueError("Positive weights required")
        z = v * w
        while stack and stack[-1][0] * w < z * stack[-1][1]:
            a, b, _ = stack.pop()
            z += a
            w += b
        stack.append((z, w, i + 1))
    out = np.empty(len(y))
    start = 0
    for z, w, end in stack:
        out[start:end] = z / w
        start = end
    return out


def projected(ages, y):
    """Ties at equal ages share a fitted value."""
    t, j, count = np.unique(ages, return_inverse=True, return_counts=True)
    return t, pava(np.bincount(j, weights=y) / count, count), j


def ceiling(d, r, mode):
    """Max covariance of role with a unit-SD nonincreasing common age fit.

    Extreme order assigns every donor the youngest allowed age and every
    recipient the oldest. Further ties put donors first in the stress cases.
    """
    age = np.r_[d, r]
    role = np.repeat([1.0, -1.0], [len(d), len(r)])
    if len(d) != len(r):
        raise ValueError("Pair counts disagree")
    if mode == "integer":
        _, fit, j = projected(age, role)
        return np.std(fit[j])
    if mode not in ("ties", "one_year"):
        raise ValueError("Unknown age order")
    order = np.lexsort((-role, age - role * (mode == "one_year")))
    return np.std(pava(role[order], np.ones(len(role))))


def benefit(values, q):
    """Lower bound on percent MSE saved relative to a pooled age projection."""
    sigma = values.std()
    delta = (values[:, 0] - values[:, 1]).mean()
    a = HALF * values.mean()
    b = a * (delta - a) / sigma**2
    c = 2 * a * q / sigma
    return (50 * (b + np.sqrt(max(b * b - c * c, 0)))) if b > c else None


def shift_limits(values, d, r):
    """No age-to-measurement links are given or inferred."""
    if values.shape != (len(d), 2) or len(r) != len(d) or not np.isfinite(values).all():
        raise ValueError("Incompatible panels")
    sd = values.std()
    gap = (values[:, 0] - values[:, 1]).mean()
    a = HALF * values.mean()
    out = {}
    for mode in ("integer", "ties", "one_year"):
        q = ceiling(d, r, mode)
        bound = gap - 2 * sd * q
        save = benefit(values, q)
        out[mode] = {
            "q": q,
            "max_age_gap": 2 * sd * q,
            "excess": bound,
            "minimum_mse_gain": save,
            "absolute_mse_saved": a * (bound - a),
            "maximum_shift": bound,
        }
    # Deleting a pair removes one age from each histogram. Protect against
    # every assignment by maximizing q over all possible age deletions.
    n = len(values)
    qmax = max(
        ceiling(np.delete(d, i), np.delete(r, j), "ties")
        for i in range(n)
        for j in range(n)
    )
    savings = [benefit(np.delete(values, i, axis=0), qmax) for i in range(n)]
    # Extremal hypothetical coupling for the two panels only. No age rows
    # are attached to a person. Rearrangement minimizes the sum of the two
    # age correlations and illustrates nonidentification of the partial r.
    z = (values - values.mean(0)) / values.std(0)
    a0 = (np.sort(d)[::-1] - np.mean(d)) / np.std(d)
    rd, ry = a0 @ z[z.sum(1).argsort()] / n
    rho = (z[:, 0] * z[:, 1]).mean()
    return {
        "age_means": [d.mean(), r.mean()],
        "gap": gap,
        "sd": sd,
        "shift": a,
        "projection": out,
        "worst_delete_q": qmax,
        "min_delete": None if None in savings else min(savings),
        "inconclusive_deletions": savings.count(None),
        "confounding": {
            "correlation": rho,
            "minimum_product_r2": rho**2,
            "extreme_r": [rd, ry],
            "extreme_partial": (rho - rd * ry) / np.sqrt((1 - rd**2) * (1 - ry**2)),
        },
    }


def gap_stats(values, seed):
    gap = values[:, 0] - values[:, 1]
    boot = counts(len(gap), np.random.default_rng(seed))
    return {
        "mean": gap.mean(),
        "interval": span((boot @ gap) / len(gap)),
        "shorter": int((gap > 0).sum()),
        "equal": int((gap == 0).sum()),
    }


def age_errors(a, weights, ages=None, *, flat=False):
    """Hold out both members. Joint loss includes donor and recipient equally."""
    w = np.atleast_2d(np.asarray(weights, float))
    n = len(a)
    if (
        a.shape != (n, 7)
        or w.shape[1] != n
        or ((w > 0).sum(1) < 3).any()
        or (w < 0).any()
    ):
        raise ValueError("Invalid age comparison")
    # Group all nonzero copies of a pair, use only training means as units.
    age = (a[:, 2:4] + a[:, 4:5] if ages is None else ages).ravel()
    sex = a[:, 5:7].ravel()
    y = a[:, :2].ravel()
    h = np.tile([1.0, -1.0], n)
    idx = np.repeat(np.arange(n), 2)
    score = {}

    def tally(name, j, pred):
        mse = np.mean((y[j] - pred) ** 2, axis=1)
        if name not in score:
            score[name] = np.zeros(len(w))
        score[name] += w[:, j.start // 2] * mse

    # Each row is a distinct set of training frequencies.
    for i in range(n):
        j = slice(2 * i, 2 * i + 2)
        u = w[:, idx].copy()
        u[:, j] = 0
        mass = u.sum(1)
        v = u / mass[:, None]
        loc = (v @ y)[:, None]
        correction = HALF * loc * h
        tally("mean", j, loc)
        tally("mean_shift", j, loc + correction[:, j])
        tally("learned_groups", j, loc + (v @ (y * h))[:, None] * h[j])
        if flat:
            continue

        def fit(target, cols, penalty, v=v, u=u, loc=loc, j=j):
            x = np.column_stack(cols)
            xc = x[None] - (v @ x)[:, None, :]
            sd = np.sqrt(np.einsum("bn,bnp,bnp->bp", v, xc, xc))
            z = xc / np.where(sd > 1e-12, sd, np.inf)[:, None, :]
            wt = z.swapaxes(1, 2) * u[:, None, :]
            rhs = wt @ (target - loc)[:, :, None]
            gram = wt @ z
            if penalty:
                beta = np.linalg.solve(gram + np.eye(len(cols)), rhs)
            else:
                beta = np.divide(rhs, gram, out=np.zeros_like(rhs), where=gram > 1e-12)
                beta = np.minimum(beta, 0)
            return loc + (z[:, j] @ beta)[..., 0]

        for key, cols, penalty in [
            ("linear", [age], False),
            ("age_sex", [age, sex], True),
        ]:
            tally(key, j, fit(y, cols, penalty))
            tally(
                key + "_shift", j, fit(y - correction, cols, penalty) + correction[:, j]
            )
        tally("refit_role", j, fit(y, [age, sex, h], True))
        # Collapse copies before monotone fitting. Linear interpolation at
        # unseen ages and a flat continuation beyond the observed training range.
        for row in np.flatnonzero(w[:, i]):
            ok = u[row] > 0
            t, jj = np.unique(age[ok], return_inverse=True)
            mass_at_age = np.bincount(jj, weights=u[row, ok])
            for name, shift in [("curve", 0), ("curve_shift", HALF * loc[row, 0])]:
                means = (
                    np.bincount(jj, weights=(y[ok] - shift * h[ok]) * u[row, ok])
                    / mass_at_age
                )
                pred = np.interp(age[j], t, pava(means, mass_at_age)) + shift * h[j]
                if name not in score:
                    score[name] = np.zeros(len(w))
                score[name][row] += w[row, i] * np.mean((y[j] - pred) ** 2)
    return {k: v / w.sum(1) for k, v in score.items()}


def age_test(a, seed, ages=None):
    n = len(a)
    base = age_errors(a, np.ones(n), ages)
    leave = age_errors(a, 1 - np.eye(n), ages)
    rng = np.random.default_rng(seed)
    reps = age_errors(a, counts(n, rng), ages)
    out = {}
    for key in ("mean", "linear", "age_sex", "curve", "refit_role", "learned_groups"):
        link = {"refit_role": "age_sex_shift", "learned_groups": "mean_shift"}.get(
            key, key + "_shift"
        )

        def delta(scores, key=key, link=link):
            return gain(scores[key], scores[link])

        drop = delta(leave)
        out[key] = {
            "gain": delta(base).item(),
            "bootstrap": span(delta(reps)),
            "omit": [drop.min(), drop.max()],
            "comparison": link,
        }
    return {"mse": {k: v.item() for k, v in base.items()}, "percent_mse": out}


def age_bound(d, r, lo, hi, curve="linear"):
    """Worst block-deletion perturbation over all possible pairings of ages.

    lo and hi enclose the ratio of every training-only mean to the overall
    mean. Construct 2x2 blocks without materializing any participant join.
    """
    n = len(d)
    ages = np.r_[d, r]
    if len(r) != n or ages.std() == 0 or n < 3 or not 0 < lo <= hi:
        raise ValueError("Invalid age histograms or mean ratios")
    z = (ages - ages.mean()) / ages.std()
    cols = [np.ones_like(z), z]
    if curve == "quadratic":
        cols.append(z * z)
    elif curve == "hinge60":
        cols.append(np.maximum(ages - 60, 0.0))
    elif curve != "linear":
        raise ValueError("Unknown age curve")
    design = np.column_stack(cols)
    if np.linalg.matrix_rank(design) < len(cols):
        raise ValueError("Degenerate age design")
    basis = np.linalg.qr(design, mode="reduced")[0]
    hat = basis @ basis.T
    h = np.repeat([1.0, -1.0], n)
    mapped = hat @ h
    q = np.sqrt(np.mean(mapped**2))
    # I - Hii for the held-out donor and recipient.
    a, b, c = 1 - hat.diagonal()[:n, None], -hat[:n, n:], 1 - hat.diagonal()[None, n:]
    det = a * c - b * b
    if np.any(det <= 1e-12):
        raise ValueError("A deletion can make the age regression singular")

    def apply(x, y):
        return (c * x - b * y) / det, (a * y - b * x) / det

    def upper(cost):
        from scipy.optimize import linear_sum_assignment

        # One use per age mark. This optimizes a cost bound, never assigns
        # ages to measurements. Histograms stay separate from telomeres.
        return cost[linear_sum_assignment(cost, maximize=True)].mean() / 2

    # m is the full-sample residual of the donor/recipient contrast on age.
    md, mr = 1 - mapped[:n, None], -1 - mapped[None, n:]
    pd, pr = apply(md, mr)
    td, tr = apply(pd, pr)
    # Projecting away any fixed vector in col(X) leaves M times the error
    # unchanged. Use its average over every possible age partner as a pilot.
    pilot = hat @ np.r_[(td - md).mean(1), (tr - mr).mean(0)]

    def cost(ratio):
        return (ratio * td - md - pilot[:n, None]) ** 2 + (
            ratio * tr - mr - pilot[None, n:]
        ) ** 2

    eps = np.sqrt(q * q + upper(np.maximum(cost(lo), cost(hi))))
    size = hi**2 * upper(pd**2 + pr**2)
    operator = (0.5 * (a + c - np.hypot(a - c, 2 * b))).min() ** -2
    return np.array([eps, size, operator])


def shift_inputs(values, k=HALF):
    """All required summaries are invariant to arbitrary cross-panel joins."""
    center = values.mean()
    ratios = (values.sum() - values.sum(1)) / ((values.size - 2) * center)
    return np.array(
        [
            values.std(),
            (values[:, 0] - values[:, 1]).mean(),
            k * center,
            ratios.min(),
            ratios.max(),
        ]
    )


def floor(inputs, bounds):
    sd, gap, half = inputs[:3]
    eps, size, operator = bounds
    diff = half * (gap - 2 * sd * eps - half * size)
    return diff, 100 * diff / (sd**2 * operator) if diff > 0 else None


def press_limits(values, d, r):
    """Certify a gain without knowing which ages attach to the readings."""
    if (
        values.shape != (len(d), 2)
        or len(d) != len(r)
        or not np.isfinite(values).all()
        or values.min() <= 0
    ):
        raise ValueError("Invalid paired data")
    full = shift_inputs(values)
    bound = age_bound(d, r, *full[-2:])
    diff, ratio = floor(full, bound)
    # Bound all deletions jointly, without assuming any particular pairing.
    omit = np.array([shift_inputs(np.delete(values, i, axis=0)) for i in range(len(d))])
    worst = np.max(
        [
            age_bound(
                np.delete(d, i), np.delete(r, j), omit[:, 3].min(), omit[:, 4].max()
            )
            for i in np.unique(d, return_index=True)[1]
            for j in np.unique(r, return_index=True)[1]
        ],
        axis=0,
    )
    cuts = [floor(row, worst)[1] for row in omit]
    # Independent perturbations of all readings by up to 0.001 T/S. SD is
    # 1-Lipschitz under RMS perturbation. Ratio bounds widened separately.
    b = 0.001
    mu = values.mean()
    widened = age_bound(
        d, r, (full[3] * mu - b) / (mu + b), (full[4] * mu + b) / (mu - b)
    )
    perturbed = min(
        floor([full[0] + b, full[1] - 2 * b, full[2] + sgn * b * HALF], widened)[0]
        for sgn in [-1, 1]
    )
    sensitivity = {
        name: floor(full, age_bound(d, r, *full[-2:], curve=name))
        for name in ("quadratic", "hinge60")
    }
    return {
        "age_bases": sensitivity,
        "relative_shift": HALF,
        "ratios": full[-2:].tolist(),
        "constants": bound.tolist(),
        "absolute_gain_floor": diff,
        "percent_floor": ratio,
        "worst_deletion_constants": worst.tolist(),
        "delete_floor": None if None in cuts else min(cuts),
        "perturbed_absolute_floor": perturbed,
        "gap_bias_tolerance": full[1] - 2 * full[0] * bound[0] - full[2] * bound[1],
        "max_relative_shift": (full[1] - 2 * full[0] * bound[0])
        / (values.mean() * bound[1]),
    }


def linear_holdout(values, ages):
    """Direct refit for an actual age-linked study. Both ages are at follow-up."""
    if values.shape != ages.shape or values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Mismatched age links")
    errors = []
    for i in range(len(values)):
        ok = np.arange(len(values)) != i
        target = values[ok].ravel()
        shift = HALF * target.mean()
        h = np.tile([1.0, -1.0], len(values))
        age = ages.ravel()
        x = np.column_stack((np.ones_like(age), age))
        keep = np.repeat(ok, 2)

        def predicted(x, y, keep=keep):
            return x[~keep] @ np.linalg.lstsq(x[keep], y, rcond=None)[0]

        errors.append(
            np.stack(
                [
                    predicted(x, target),
                    predicted(x, target - h[keep] * shift) + shift * h[~keep],
                    predicted(np.column_stack((x, h)), target),
                ]
            )
            - values[i]
        )
    e = np.array(errors)

    def score(e):
        return np.mean(e**2, axis=(0, 2))

    ordinary = score(e)
    centered = score(e - e.mean(0))
    return {
        "mse": ordinary.tolist(),
        "within_group": centered.tolist(),
        "shift_vs_age": gain(ordinary[0], ordinary[1]),
        "shift_vs_learned": gain(ordinary[2], ordinary[1]),
        "centered_gain": gain(centered[0], centered[1]),
    }


def gap_control(x, seed):
    """Individual gap errors in bp. Signs in duplicate control favor the shift."""

    def estimates(w):
        f = Folds(w)
        return np.stack([f.error(x, p) for p in (0, 520, f.average(x[None]))], axis=-1)

    obs = estimates(np.ones(len(x)))[0]
    boot = estimates(counts(len(x), np.random.default_rng(seed)))
    return {
        "n": len(x),
        "mean": x.mean(),
        "sd": x.std(ddof=1),
        "above": int((x > 321).sum()),
        "rmse": obs.tolist(),
        "gain": [gain(obs[i], obs[1]) for i in [0, 2]],
        "bootstrap": [
            span(gain(boot[:, i], boot[:, 1])) if boot[:, i].min() > 0 else None
            for i in [0, 2]
        ],
        "worst_change_mse_vs_zero": [1040 * (x.mean() + b) - 520**2 for b in [-25, 25]],
    }


def group_holdout(values, seed):
    # No age information, study-specific units learned out of fold.
    a = np.column_stack((values, np.zeros((len(values), 5))))
    obs = age_errors(a, np.ones(len(a)), flat=True)
    reps = age_errors(a, counts(len(a), np.random.default_rng(seed)), flat=True)
    return {
        key: {
            "gain": gain(obs[key], obs["mean_shift"]).item(),
            "bootstrap": span(gain(reps[key], reps["mean_shift"])),
        }
        for key in ["mean", "learned_groups"]
    }
