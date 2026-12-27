"""Can different same-age allocations give different adjusted directions?"""

import numpy as np

from .sources import check


def witness(age, source, obs):
    from .totals import bounds

    rng = np.random.default_rng(406)
    x = np.sort(age)
    options = [(a, sum(x == a) - len(obs[a])) for a in np.unique(x)]
    fixed = np.concatenate([obs[a] for a, _ in options])
    add = np.concatenate([np.repeat(a, k) for a, k in options])
    check(len(add) == 24)
    years = np.concatenate([np.repeat(a, len(obs[a])) for a, _ in options] + [add])
    yc = years - years.mean()
    yc = yc / np.sqrt(yc @ yc)
    eligible = 0
    for start in range(0, 100000, 1000):
        extra = np.column_stack([rng.choice(obs[a], 1000) for a in add])
        sy = fixed.sum() + extra.sum(1)
        syy = fixed @ fixed + (extra**2).sum(1)
        r = (fixed @ yc[: len(fixed)] + extra @ yc[len(fixed) :]) / np.sqrt(
            syy - sy**2 / len(x)
        )
        for i in np.where(abs(r - 0.3141) < 0.00005)[0]:
            eligible += 1
            values = np.r_[fixed, extra[i]]
            check(abs(np.corrcoef(values, years)[0, 1] - r[i]) < 1e-10)
            d = {a: values[years == a] for a, _ in options}
            b = bounds(age, source, d, 20, 60, True)
            lo, hi = b["adjusted"]
            if lo < 0 < hi:
                return {
                    "found": True,
                    "tries": int(start + i + 1),
                    "eligible": eligible,
                    "r": r[i],
                    "pooled": b["pooled"][0],
                    "adjusted": [lo, hi],
                    "per_decade": b["per_decade"],
                    "stable": bool(lo < -0.02 and hi > 0.02),
                }
    return {"found": False, "tries": 100000, "eligible": eligible}


def visible(age, source, obs):
    """Construct two source allocations independent of every missing response.

    Only the iPSC group spans both age bands. Its between-band difference
    equals the coefficient of the older flag after including source.
    """
    check(set(age) == set(obs) and set(source) == {"Sorted", "iPSC"})
    old = []
    adult = []
    swaps = []
    missing = 0
    for a, values in obs.items():
        ys = np.sort(values)
        cells = source[age == a]
        n = int(sum(cells == "iPSC"))
        check(len(cells) >= len(ys) >= n and np.isfinite(ys).all())
        missing += len(cells) - len(ys)
        if a >= 60:
            check(n == len(cells))
            old.extend(ys)
        elif n:
            check(a >= 30)
            adult.extend(ys[-n:])
            # Match extremes without using a mark twice.
            for i in range(min(n, len(ys) - n)):
                swaps.append(ys[-1 - i] - ys[i])
    check(len(adult) > 0 and len(old) > 0)
    start = np.mean(old) - np.mean(adult)
    path = start + np.cumsum([0.0, *sorted(swaps, reverse=True)]) / len(adult)
    return {
        "unassigned": missing,
        "adult": len(adult),
        "older": len(old),
        "swaps": len(swaps),
        "adjusted": [float(start), float(path[-1])],
        "after_four": float(path[min(4, len(swaps))]),
    }
