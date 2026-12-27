"""Predict a masked blood-cell measurement. All inputs are numeric, in memory.

The leading dimensions of a fit may index resamples, held-out people, or both.
Training counts are zero for every copy of a held-out individual.
"""

import math
from itertools import islice, permutations, product

import numpy as np

REPS = 4000
BLOCK = 64


def interval(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def bootstrap(n, rng, size=REPS):
    if n < 3:
        raise ValueError("Not enough people")
    w = rng.multinomial(n, np.full(n, 1 / n), size=size)
    while (bad := (w > 0).sum(1) < 3).any():
        w[bad] = rng.multinomial(n, np.full(n, 1 / n), size=bad.sum())
    return w


def batches(a, n=BLOCK):
    for i in range(0, len(a), n):
        yield a[i : i + n]


def ridge(x, y, w, test, penalty=1.0):
    """Weighted training-only standardization and fit, intercept unpenalized."""
    mass = w.sum(-1, keepdims=True)
    if (mass <= 0).any() or (w < 0).any() or penalty < 0:
        raise ValueError("Bad weights")
    p = w / mass
    ym = (p * y).sum(-1, keepdims=True)
    xm = (p[..., None] * x).sum(-2, keepdims=True)
    dx = x - xm
    scale = np.sqrt((p[..., None] * dx**2).sum(-2, keepdims=True))
    scale = np.where(scale > 1e-12, scale, np.inf)
    z = dx / scale
    zw = (z * w[..., None]).swapaxes(-1, -2)
    g = zw @ z
    h = zw @ (y - ym)[..., None]
    if penalty:
        b = np.linalg.solve(g + penalty * np.eye(x.shape[-1]), h)
    else:
        b = np.linalg.pinv(g, hermitian=True) @ h
    pred = ym + (((test - xm) / scale) @ b)[..., 0]
    return pred, b[..., -1, 0]


def reassignment(groups, rng=None):
    """Every distinct index permutation within strata, or fixed Monte Carlo draws."""
    sets = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    if rng is None:
        if math.prod(math.factorial(len(a)) for a in sets) > 200000:
            raise ValueError("Too many assignments")
        for perm in product(*(permutations(s) for s in sets)):
            ix = np.arange(len(groups))
            for ix0, ix1 in zip(sets, perm):
                ix[ix0] = ix1
            yield ix
    else:
        yield np.arange(len(groups))
        for _ in range(4999):
            ix = np.arange(len(groups))
            for s in sets:
                ix[s] = rng.permutation(s)
            yield ix


def blocks(it):
    while entries := list(islice(it, BLOCK)):
        yield np.array(entries)


def ratio(base, new):
    """Return percent RMSE reduction. Undefined for a perfect baseline."""
    return 100 * (
        1 - np.divide(new, base, out=np.full(np.shape(new), np.nan), where=base > 1e-12)
    )


def errors(x, y, cue, w, penalty=1.0):
    n = len(y)
    mask = w[:, None, :] * (1 - np.eye(n))

    def run(features):
        if not features.shape[-1]:
            return (mask * y).sum(2) / mask.sum(2), None
        pred, slope = ridge(
            features[:, None], y, mask, features[:, :, None, :], penalty
        )
        return pred[..., 0], slope

    base, _ = run(x[None])
    a = np.concatenate(
        [np.broadcast_to(x, (len(cue),) + x.shape), cue[..., None]], axis=2
    )
    plus, slope = run(a)
    positive = np.where(slope > 0, plus, base)

    def rmse(p):
        return np.sqrt((w * (p - y) ** 2).sum(-1) / w.sum(-1))

    return np.stack(
        np.broadcast_arrays(*[rmse(p) for p in (base, plus, positive)]), axis=-1
    )


def check(x, y, cue, groups, seed, exact):
    """All inputs and outcomes are aligned by individual before this call."""
    n = len(y)
    if (
        x.ndim != 2
        or x.shape[0] != n
        or y.shape != cue.shape
        or y.shape != (n,)
        or groups.shape != (n,)
        or not np.isfinite(np.column_stack([x, y, cue])).all()
        or n < 5
    ):
        raise ValueError("Expected finite person-aligned data")
    w = np.ones((1, n))
    base, plus, positive = errors(x, y, cue[None], w)[0]
    if base <= 1e-12:
        raise ValueError("Perfect baseline")
    gain = ratio(base, plus)
    _, slope = ridge(np.column_stack([x, cue]), y, w, np.column_stack([x, cue]))
    drop = errors(x, y, cue[None], 1 - np.eye(n))
    rng = np.random.default_rng(seed)
    boot = np.concatenate(
        [errors(x, y, cue[None], c) for c in batches(bootstrap(n, rng))]
    )
    good = boot[:, 0] > 1e-12
    ci = interval(ratio(boot[good, 0], boot[good, 1]))
    null = np.concatenate(
        [
            errors(x, y, cue[idx], w)[:, 1]
            for idx in blocks(reassignment(groups, None if exact else rng))
        ]
    )
    same = int((null <= plus + 1e-12).sum())
    low = ratio(drop[:, 0], drop[:, 1]).min()
    return {
        "n": n,
        "baseline": base,
        "linked": plus,
        "positive_only": positive,
        "gain": gain,
        "slope_per_sd": slope.item(),
        "interval": ci,
        "bootstrap_n": int(good.sum()),
        "minimum_delete_gain": low,
        "as_good": same,
        "assignments": len(null),
        "exact": exact,
        "passed": bool(
            gain >= 5
            and ci[0] > 0
            and slope.item() > 0
            and low > 0
            and same / len(null) <= 0.05
        ),
    }


def contrast(x, signal, n_dc, seed=8102):
    """Cross-group ordering. Every tested pair is omitted together from fitting."""
    n = len(x)
    pairs = np.array(list(product(range(n_dc), range(n_dc, n))))
    w = np.ones((len(pairs), n))
    w[np.arange(len(w))[:, None], pairs] = 0
    target = (np.arange(n) < n_dc).astype(float)

    def concord(scores):
        d = scores[:, 0] - scores[:, 1]
        return (d > 1e-12) + 0.5 * (abs(d) <= 1e-12)

    def scores(a):
        pred, _ = ridge(a, target, w, a[pairs])
        return concord(pred).mean()

    c = concord(-signal[pairs]).reshape(n_dc, -1)
    rng = np.random.default_rng(seed)
    a = bootstrap(n_dc, rng)
    b = bootstrap(n - n_dc, rng)
    return {
        "dc": n_dc,
        "other": n - n_dc,
        "pairs": c.size,
        "credit": c.sum(),
        "raw": c.mean(),
        "interval": interval(((a @ c) * b).sum(1) / c.size),
        "baseline": scores(x),
        "linked": scores(np.column_stack([x, signal])),
    }


def age_basis(age, female):
    return np.column_stack(
        [female, np.minimum(age, 1), np.clip(age - 1, 0, 17), np.maximum(age - 18, 0)]
    )


def transfer(train, test, w):
    """Transport a common length departure, an additive fixed-slope rule."""

    def inputs(a):
        age, female, g, length = a.T
        return age_basis(age, female), g, length

    x, g, y = inputs(train)
    z, gt, _ = inputs(test)
    gap, _ = ridge(x, y - g, w, z, 0.0)
    full, hold = np.column_stack([x, g]), np.column_stack([z, gt])
    return {
        "shared": gt + gap,
        "age": ridge(x, y, w, z, 0.0)[0],
        "copy": np.broadcast_to(gt, gap.shape),
        "mean_gap": gt + ((w @ (y - g)) / w.sum(1))[:, None],
        "ols": ridge(full, y, w, hold, 0.0)[0],
        "ridge": ridge(full, y, w, hold, 1.0)[0],
    }


def metrics(pred, y, w):
    p = w / w.sum(-1, keepdims=True)
    e = pred - y
    bias = (e * p).sum(-1)
    return np.stack(
        [
            np.sqrt((e**2 * p).sum(-1)),
            np.sqrt(((e - bias[..., None]) ** 2 * p).sum(-1)),
            bias,
        ],
        -1,
    )


def shift_check(train, test, groups, seed):
    """Resample training and evaluation populations independently, paired by model."""
    if any(
        a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all()
        for a in (train, test)
    ):
        raise ValueError("Expected age, female, granulocyte and lymphocyte columns")
    y = test[:, -1]
    w = np.ones((1, len(train)))
    fit = transfer(train, test, w)
    final = {k: metrics(v, y, np.ones((1, len(test))))[0] for k, v in fit.items()}
    deleted = {k: metrics(v, y, 1 - np.eye(len(test))) for k, v in fit.items()}
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in fit}
    for size in [BLOCK] * (REPS // BLOCK) + [REPS % BLOCK]:
        if size:
            ps = transfer(train, test, bootstrap(len(train), rng, size))
            draws = bootstrap(len(test), rng, size)
            for k, v in ps.items():
                samples[k].append(metrics(v, y, draws))
    result = {}
    samples = {k: np.concatenate(a) for k, a in samples.items()}
    passed = True
    for k, entry in final.items():
        values = dict(zip(("rmse", "centered", "bias"), entry))
        result[k] = values
        if k == "shared":
            continue
        for j, name in enumerate(["raw", "center"]):
            gain = ratio(entry[j], final["shared"][j])
            ci = interval(ratio(samples[k][:, j], samples["shared"][:, j]))
            low = ratio(deleted[k][:, j], deleted["shared"][:, j]).min()
            values[name] = {"gain": gain, "interval": ci, "delete_floor": low}
            passed = passed and gain >= 5 and low > 0 and ci[0] > 0
    if groups is None:
        return belgium_diagnostics(test, fit, result, len(train), passed)
    g = test[:, 2]
    null = np.concatenate(
        [
            np.sqrt(((fit["shared"] - g + g[i] - y) ** 2).mean(1))
            for i in blocks(reassignment(groups))
        ]
    )
    same = int((null <= final["shared"][0] + 1e-12).sum())
    return {
        "train": len(train),
        "n": len(test),
        "models": result,
        "assignments": len(null),
        "as_good": same,
        "passed": bool(passed and same / len(null) < 0.05),
    }


def worst_margin(age, linked, y, d):
    """Smallest MSE advantage for errors up to d on both held-site assays."""
    if d < 0:
        raise ValueError("Expected nonnegative radius")
    # The squared L error cancels. In G error, age loss minus linked loss
    # is concave. Thus the minimum over a box is attained at a corner.
    return np.minimum.reduce(
        [
            (age - y + u) ** 2 - (linked - y + u + v) ** 2
            for u, v in product([-d, d], repeat=2)
        ]
    ).mean()


def radius(age, linked, y):
    if worst_margin(age, linked, y, 0) <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while worst_margin(age, linked, y, hi) > 0:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if worst_margin(age, linked, y, mid) > 0:
            lo = mid
        else:
            hi = mid
    return lo


def pairs(age, g, y, base, linked):
    ix = np.argsort(age, kind="stable")
    left, right = ix[: 2 * (len(ix) // 2)].reshape(-1, 2).T

    def diff(a):
        return a[left] - a[right]

    def err(a):
        return np.sqrt(np.mean((diff(a) - diff(y)) ** 2))

    shift = linked - g
    # Exchange changes a pair's SSE by 2 * delta(G) * delta(L - fitted gap).
    product = diff(g) * diff(y - shift)
    wins = int((product > 1e-12).sum())
    n = int((np.abs(product) > 1e-12).sum())
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2**n)
    return {
        "pairs": len(left),
        "tie_order_wins": order_limits(age, g, y - shift),
        "age_gap_median": np.median(np.abs(diff(age))),
        "age_gap_max": np.max(np.abs(diff(age))),
        "wins": wins,
        "non_ties": n,
        "tail": p,
        "linked_difference_rmse": err(linked),
        "age_difference_rmse": err(base),
    }


def local(age, g, y):
    """Training-only local calibration via leave-one-person-out ridge and OLS."""
    simple = age_basis(age, np.zeros_like(age))[:, 1:]
    spline = np.column_stack(
        [age, *(np.maximum(age - k, 0) for k in (1, 5, 12, 18, 30, 45, 60, 75))]
    )

    def out(x, p):
        pred = np.concatenate(
            [
                ridge(
                    x, y, 1 - (idx[:, None] == np.arange(len(y))), x[idx, None, :], p
                )[0][:, 0]
                for idx in batches(np.arange(len(y)))
            ]
        )
        return np.sqrt(np.mean((pred - y) ** 2))

    return {
        "simple": out(simple, 0.0),
        "spline": out(spline, 1.0),
        "plus": out(np.column_stack([spline, g]), 1.0),
    }


def belgium_diagnostics(test, fit, result, n, passed):
    age, _, g, y = test.T
    base = fit["age"][0]
    pred = fit["shared"][0]
    paired = pairs(age, g, y, base, pred)
    local_fit = local(age, g, y)
    age_ok = all(
        t["gain"] >= 5 and t["interval"][0] > 0 and t["delete_floor"] > 0
        for t in [result["age"]["raw"], result["age"]["center"]]
    )
    measure = (
        age_ok
        and result["shared"]["rmse"]
        <= 0.95 * min(local_fit["simple"], local_fit["spline"])
        and paired["non_ties"] > 0
        and paired["wins"] / paired["non_ties"] >= 0.70
        and paired["tail"] < 0.01
    )
    by_age = {}
    for k, idx in [
        ("children", age < 18),
        ("adults", (age >= 18) & (age < 60)),
        ("older", age >= 60),
    ]:
        by_age[k] = {
            "n": int(idx.sum()),
            **{
                name: np.sqrt(np.mean((p[0, idx] - y[idx]) ** 2))
                for name, p in fit.items()
            },
        }
    return {
        "n": len(test),
        "train": n,
        "models": result,
        "local_rmse": local_fit,
        "pairing": paired,
        "by_age": by_age,
        "radius_kb": radius(base, pred, y),
        "measurement": bool(measure),
        "equation": bool(
            measure and passed and result["shared"]["rmse"] <= 0.95 * local_fit["plus"]
        ),
    }


def adjusted(test, groups, w, source_pred, local_fits=True):
    """Recalibrate only with labels outside the evaluated block."""
    age, female, g, y = test.T
    mask = w[:, None, :] * (groups[:, None] != groups)
    mass = mask.sum(-1)
    if np.any(mass <= 0):
        raise ValueError("Need at least two target blocks")

    def corrected(pred):
        return pred - np.einsum("bij,bj->bi", mask, pred - y) / mass

    a = {key: corrected(pred) for key, pred in source_pred.items() if key != "mean_gap"}
    a["offset_copy"] = a.pop("copy")
    a["copy"] = source_pred["copy"]
    if local_fits:
        simple = age_basis(age, female)
        flexible = np.column_stack(
            [simple, *(np.maximum(age - k, 0.0) for k in [5, 12, 30, 45, 60, 75])]
        )
        for k, x in (("local", simple), ("flex", flexible)):
            for name, design in [(k, x), (k + "_plus", np.column_stack([x, g]))]:
                a[name] = ridge(design, y, mask, design[:, None, :])[0][..., 0]
    return a


def recalibrated(source, test):
    """Exploratory person-held-out estimates in earlier panels."""
    preds = transfer(source, test, np.ones((1, len(source))))
    w = np.ones((1, len(test)))
    fitted = adjusted(test, np.arange(len(test)), w, preds, local_fits=False)
    return {k: metrics(pred, test[:, 3], w)[0].tolist() for k, pred in fitted.items()}


def family_null(train, test, groups, adj, rng):
    """Within-cluster residual exchange leaves every calibration mean unchanged."""
    x = age_basis(*train[:, :2].T)
    z = age_basis(*test[:, :2].T)
    path = ridge(x, train[:, 2], np.ones((1, len(train))), z, 0.0)[0][0]
    departure = test[:, 2] - path
    e = adj - test[:, 3]
    mobile = (groups[:, None] == groups).sum(0) > 1
    if not mobile.any():
        raise ValueError("No possible exchanges")
    obs = np.mean(e**2, axis=1)[0]
    null = []
    for idx in blocks(reassignment(groups, rng)):
        null.extend(np.mean((e + departure[idx] - departure) ** 2, axis=1))
    return {
        "exact": exact(groups, departure, e[0]),
        "exchanged_subset_n": int(mobile.sum()),
        "n": len(groups),
        "rmse_all": np.sqrt(obs),
        "rmse_subset": np.sqrt(np.mean(e[:, mobile] ** 2)),
        "null_median_rmse": np.sqrt(np.median(null)),
        "null_median_subset_rmse": np.sqrt(
            max(
                0.0,
                (np.median(null) * len(groups) - (e[:, ~mobile] ** 2).sum())
                / mobile.sum(),
            )
        ),
        "as_good": int((np.array(null) <= obs + 1e-12).sum()),
        "draws": len(null),
    }


def family_check(train, test, groups, seed):
    _, code = np.unique(groups, return_inverse=True)
    n = code.max().item() + 1
    if code.shape != (len(test),) or n < 4:
        raise ValueError("Invalid blocks")
    rng = np.random.default_rng(seed)
    source = np.ones((1, len(train)))
    original = transfer(train, test, source)
    target = np.ones((1, len(test)))
    y = test[:, 3]
    adj = adjusted(test, code, target, original)
    null = family_null(train, test, code, adj["shared"], rng)

    def evaluate(pred, w):
        return {k: metrics(a, y, w) for k, a in adjusted(test, code, w, pred).items()}

    deleted = evaluate(original, (1 - np.eye(n))[:, code])
    samples = {k: [] for k in adj}
    for w in batches(bootstrap(n, rng)):
        predicted = transfer(train, test, bootstrap(len(train), rng, len(w)))
        draws = evaluate(predicted, w[:, code])
        for key, value in draws.items():
            samples[key].append(value)
    samples = {k: np.concatenate(a) for k, a in samples.items()}
    data = {k: metrics(p, y, target)[0] for k, p in adj.items()}
    results = {}
    for k, v in data.items():
        rec = dict(zip(["rmse", "centered", "bias"], v))
        results[k] = rec
        if k == "shared":
            continue
        for j, name in enumerate(["raw", "center"]):
            ci = interval(ratio(samples[k][:, j], samples["shared"][:, j]))
            low = ratio(deleted[k][:, j], deleted["shared"][:, j]).min()
            gain = ratio(v[j], data["shared"][j])
            rec[name] = {
                "gain": gain,
                "interval": ci,
                "delete_floor": low,
                "passed": bool(gain >= 5 and ci[0] > 0 and low > 0),
            }

    def passes(k):
        return all(results[k][metric]["passed"] for metric in ["raw", "center"])

    signal = null["as_good"] / null["draws"] <= 0.05 and all(
        passes(k) for k in ("age", "local", "flex")
    )
    return {
        "n": len(test),
        "clusters": n,
        "models": results,
        "swap": null,
        "measurement": signal,
        "equation": signal and all(passes(k) for k in results if k != "shared"),
        "uncalibrated": {
            k: metrics(a, y, target)[0].tolist() for k, a in original.items()
        },
    }


def exact(group, departure, e):
    """Count within-block index assignments with MSE at most observed + 1e-12.

    e is calibrated prediction minus observed. An exchange preserves every
    block sum and hence every fitted offset. Squared loss changes add across
    blocks, so two lists of partial sums suffice for the full count.
    """
    group = np.asarray(group)
    departure = np.asarray(departure, dtype=float)
    e = np.asarray(e, dtype=float)
    if (
        group.ndim != 1
        or not group.size
        or departure.shape != group.shape
        or e.shape != group.shape
        or np.any(np.not_equal(group, group))
        or not np.isfinite(departure).all()
        or not np.isfinite(e).all()
    ):
        raise ValueError("Expected matching nonempty vectors with finite residuals")

    sets = [np.flatnonzero(group == k) for k in np.unique(group)]
    left, right = np.zeros(1), np.zeros(1)
    for idx in sorted(sets, key=len, reverse=True):
        if len(idx) == 1:
            continue
        if left.size > right.size:
            left, right = right, left
        count = math.factorial(len(idx))
        if left.size * count > 2_000_000:
            raise ValueError("Too many partial sums for exact enumeration")
        # Keep ties with multiplicity. The identity permutation comes first.
        d = departure[idx]
        delta = np.fromiter(permutations(d), dtype=(float, len(d)), count=count)
        delta -= d
        delta += e[idx]
        change = np.einsum("ij,ij->i", delta, delta)
        change -= change[0]
        left = np.add.outer(left, change).ravel()

    left.sort()
    wins = np.searchsorted(left, group.size * 1e-12 - right, side="right")
    return {"assignments": int(left.size * right.size), "as_good": int(wins.sum())}


def family_ceiling(error, excess):
    """Sharp RMSE maximum under leave-whole-block-out offset calibration."""
    e = np.asarray(error, float)
    n = len(e)
    if e.shape != (n,) or not np.isfinite(e).all() or not 0 <= excess <= n - 2:
        raise ValueError("Invalid family budget")
    r = np.sort(e - e.mean())
    c = np.r_[0.0, np.cumsum(r)]
    best = np.full((n + 1, excess + 1), -np.inf)
    best[0, 0] = 0.0
    for end in range(1, n + 1):
        for k in range(1, min(end, excess + 1) + 1):
            s = c[end] - c[end - k]
            extra = (2 / (n - k) + k / (n - k) ** 2) * s * s
            dest = best[end, k - 1 :]
            np.maximum(dest, best[end - k, : excess + 2 - k] + extra, out=dest)
    return np.sqrt((r @ r + best[n].max()) / n)


def curve(e, d):
    """MSE polynomial in the fraction of the granulocyte departure."""
    a, b, c = np.mean(e * e), 2 * np.mean(d * e), np.mean(d * d)
    w = np.clip(-b / (2 * c), 0.0, 1.0) if c > 0 else 0.0
    return {
        "mse": [a, b, c],
        "hindsight_weight": w,
        "floor_rmse": np.sqrt(max(0, a + b * w + c * w * w)),
    }


def envelope(reference, test, group, seed, excess=None):
    """Simultaneous on-sample comparison against age splines and source age controls."""
    n = len(test)
    _, labels = np.unique(group, return_inverse=True)
    levels = labels.max().item() + 1
    if labels.shape != (n,) or levels < 3:
        raise ValueError("Invalid resampling units")
    age, female, g, y = test.T
    age_x = np.column_stack(
        [female, age, *(np.maximum(age - k, 0) for k in [1, 5, 12, 18, 30, 45, 60, 75])]
    )
    paths = []
    same_input = []
    for a in reference.values():
        out = transfer(a, test, np.ones((1, len(a))))
        base = out["age"][0]
        d = out["shared"][0] - base
        paths.extend([base - y, d])
        same_input.extend([out["ridge"][0] - y, out["ols"][0] - y])

    def adjust(e, w):
        # Solve the offset separately for each block. For singletons this
        # uses O(n) work, without allocating an n by n exclusion matrix.
        others = w.sum(-1, keepdims=True) - (
            w if levels == n else (w @ indicator)[:, labels]
        )
        own = w * e
        external = own.sum(-1, keepdims=True) - (
            own if levels == n else (own @ indicator)[:, labels]
        )
        return e - external / others

    indicator = None if levels == n else np.eye(levels)[labels]

    def variations(a, b, c, d):
        return [a + 0.4 * b, a + 0.6 * b, c + 0.4 * d, c + 0.6 * d]

    def evaluate(w):
        a, b, c, d = [adjust(e, w) for e in paths]
        corners = variations(a, b, c, d)

        def errors(e):
            return metrics(e, 0.0, w)[:, :2]

        # This age-only comparison has every target label, even those being scored.
        oracle = ridge(age_x, y, w, age_x, 0.0)[0] - y
        control = np.minimum.reduce([errors(a), errors(c), errors(oracle)])
        ceiling = np.maximum.reduce([errors(e) for e in corners])
        middle = errors((a + c) / 2 + (b + d) / 4)
        return np.stack([control, ceiling, middle, errors(oracle)], axis=1)

    unit = np.ones((1, n))
    observed = evaluate(unit)[0]
    draws = np.concatenate(
        [
            evaluate(w[:, labels])
            for w in batches(bootstrap(levels, np.random.default_rng(seed)))
        ]
    )

    def comparison(index):
        result = {"rmse": observed[index, 0], "centered": observed[index, 1]}
        for j, k in enumerate(["raw", "center"]):
            gain = ratio(observed[0, j], observed[index, j])
            values = ratio(draws[:, 0, j], draws[:, index, j])
            ok = np.isfinite(values)
            ci = interval(values[ok]) if ok.any() else None
            result[k] = {
                "gain": gain,
                "interval": ci,
                "valid_draws": int(ok.sum()),
                "passed": bool(gain >= 5 and ok.all() and ci[0] > 0),
            }
        return result

    all_rules = comparison(1)
    a, b, c, d = [adjust(e, unit)[0] for e in paths]
    record = {
        "n": n,
        "age_floor": observed[0].tolist(),
        "spline_rmse": observed[3, 0],
        "corners": all_rules,
        "half": comparison(2),
        "curves": {
            "fresh": curve(a, b),
            "frozen": curve(c, d),
            "mean": curve((a + c) / 2, (b + d) / 2),
        },
        "free_rmse": [np.sqrt(np.mean(adjust(e, unit) ** 2)) for e in same_input],
        "passed": all_rules["raw"]["passed"] and all_rules["center"]["passed"],
    }
    if excess is not None:
        base = (paths[0] + paths[2]) / 2
        mid = base + (paths[1] + paths[3]) / 4
        check = pairs(age, 0.5 * g, y, y + base, y + mid)
        record["pairing"] = check
        record["passed"] = (
            record["passed"]
            and check["non_ties"] > 0
            and check["wins"] >= 0.7 * check["non_ties"]
            and check["tail"] < 0.01
        )
        record["local"] = local(age, g, y)
        record["family_ceiling"] = {
            "max_excess": excess,
            "corners": max(family_ceiling(e, excess) for e in variations(*paths)),
            "half": family_ceiling(mid, excess),
        }
    return record


def differences(ref, test, seed, limit=None):
    """Post-score sensitivity of the full link, preserving every earlier decision."""
    age, _, g, y = test.T
    n = len(test)
    design = np.column_stack(
        [age, *(np.maximum(age - k, 0) for k in [1, 5, 12, 18, 30, 45, 60, 75])]
    )

    def oracle(w):
        error = ridge(design, y, w, design, 0.0)[0] - y
        return np.sqrt((w * error**2).sum(1) / w.sum(1))

    preds = {}
    for k, a in ref.items():
        fit = transfer(a, test, np.ones((1, len(a))))
        for key in ("age", "shared", "ols", "ridge"):
            preds[k + "_" + key] = fit[key][0]
    preds["full"] = (preds["fresh_shared"] + preds["frozen_shared"]) / 2

    def score(w):
        floor = oracle(w)

        def rms(p):
            return metrics(p, y, w)[:, 1]

        linked = [rms(p) for k, p in preds.items() if not k.endswith("_age")]
        return np.stack([floor, linked[-1], np.maximum.reduce(linked)], axis=1)

    unit = np.ones((1, n))
    obs = score(unit)[0]
    draws = np.concatenate(
        [score(w) for w in batches(bootstrap(n, np.random.default_rng(seed)))]
    )

    def paired(j):
        return {
            "centered": obs[j],
            "gain": ratio(obs[0], obs[j]),
            "interval": interval(ratio(draws[:, 0], draws[:, j])),
        }

    e = preds["full"] - y
    res = {
        "n": n,
        "age_minimum": obs[0],
        "full": paired(1),
        "worst_linked": paired(2),
        "pair_rmse": {
            "full": obs[1] * np.sqrt(2 * n / (n - 1)),
            "age": obs[0] * np.sqrt(2 * n / (n - 1)),
        },
        "centered": {k: np.std(p - y) for k, p in preds.items()},
        "age_neighbors": pairs(
            age, g, y, (preds["fresh_age"] + preds["frozen_age"]) / 2, preds["full"]
        ),
    }
    # Deliberately break row association within exact age ties. A thought
    # experiment on complete rows, not a proposed relinking of individuals.
    worst = e.copy()
    for a in np.unique(age):
        idx = np.flatnonzero(age == a)
        order = idx[np.argsort(y[idx])]
        worst[order] += np.sort(g[idx])[::-1] - g[order]
    res["worst_tied_age_centered"] = np.std(worst)
    if limit is not None:
        ceilings = {
            k: family_ceiling(p - y, limit)
            for k, p in preds.items()
            if k in ("full", "fresh_shared", "frozen_shared")
        }
        res["family_ceilings"] = ceilings
        res["minimum_gain"] = ratio(obs[0], ceilings["full"])
    return res


def equal_age(ref, test, seed):
    """Contrast every pair at an identical numeric age, weighting age groups equally."""
    age, _, g, y = test.T
    _, label, count = np.unique(age, return_inverse=True, return_counts=True)
    if count.max() > 8 or (count >= 2).sum() < 3:
        raise ValueError("Expect multiple small tied groups")
    blocks = [np.flatnonzero(label == i) for i in np.flatnonzero(count >= 2)]
    endpoints = []
    weights = []
    for i, ix in enumerate(blocks):
        for a, b in zip(*np.triu_indices(len(ix), 1)):
            endpoints.append((ix[a], ix[b]))
            weights.append(i)
    i, j = np.array(endpoints).T
    dx = g[i] - g[j]
    dy = y[i] - y[j]
    n = len(blocks)

    def average(x):
        return np.bincount(weights, weights=x) / np.bincount(weights)

    w = bootstrap(n, np.random.default_rng(seed))
    delete = 1 - np.eye(n)
    null = average(dy**2)

    def describe(diff):
        loss = average((diff - dy) ** 2)
        boot = ratio(np.sqrt(w @ null), np.sqrt(w @ loss))
        return {
            "rmse": np.sqrt(loss.mean()),
            "gain": ratio(np.sqrt(null.mean()), np.sqrt(loss.mean())),
            "interval": interval(boot),
            "delete_min": ratio(np.sqrt(delete @ null), np.sqrt(delete @ loss)).min(),
        }

    scores = {"half": describe(0.5 * dx), "full": describe(dx)}
    for name, a in ref.items():
        fits = transfer(a, test, np.ones((1, len(a))))
        for key in ["ols", "ridge"]:
            pred = fits[key][0]
            scores[name + "_" + key] = describe(pred[i] - pred[j])
    ix = np.concatenate(blocks)
    factor = np.sqrt(2 / (count[label[ix]] - 1))
    tally = exact(label[ix], g[ix] * factor, (g[ix] - y[ix]) * factor)
    return {
        "n": len(ix),
        "ages": n,
        "pairs": len(i),
        "ordered": int((dx * dy > 0).sum()),
        "ties": int((dx * dy == 0).sum()),
        "age_rmse": np.sqrt(null.mean()),
        "scores": scores,
        "exact": tally,
    }


def order_limits(age, g, outcome):
    """Exact matching-win range over all orderings of intact rows at each age."""
    states = {None: (0, 0)}
    for a in np.unique(age):
        ix = np.flatnonzero(age == a)
        if len(ix) > 8:
            raise ValueError("Age tie too large for ordered enumeration")
        nxt = {}
        for left, (low, high) in states.items():
            for seq in permutations(ix):
                z = seq if left is None else (left,) + seq
                wins = sum(
                    int((g[i] - g[j]) * (outcome[i] - outcome[j]) > 1e-12)
                    for i, j in zip(z[::2], z[1::2])
                )
                pending = z[-1] if len(z) % 2 else None
                lo, hi = nxt.get(pending, (len(age), -1))
                nxt[pending] = (min(lo, low + wins), max(hi, high + wins))
        states = nxt
    return [min(i for i, j in states.values()), max(j for i, j in states.values())]
