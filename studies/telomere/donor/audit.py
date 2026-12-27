"""Direct binary-outcome scores, sign and chart sensitivity checks."""

from itertools import product

import numpy as np

from biotwinbench.simulators import telomere_donor as m


def direct(prediction, counts, totals, rule):
    if rule == "brier":
        pos = (1 - prediction) ** 2
        neg = prediction**2
    elif rule == "log":
        pos = -np.log(prediction)
        neg = -np.log1p(-prediction)
    else:
        raise ValueError("Unknown score")
    return np.sum(counts * pos + (totals - counts) * neg, axis=-1)


def check(panel, year, record):
    bounds = record["sensitivity"]["counts"]
    n, mtest = map(np.array, ([c[2][0] for c in block] for block in panel[:2]))
    counts = np.array(list(product(*(range(a, b + 1) for a, b in bounds))))

    def lookup(c):
        t, s, _ = c
        return min([1.0] + [p for x, p in zip(t, s, strict=True) if x <= year])

    src, dst, pool = [np.array(list(map(lookup, curves))) for curves in panel]
    age = np.average(src[:2], weights=n[:2])
    older = np.array([age, age])
    gains = (
        1000
        * (
            direct(older, counts, mtest[:2], "brier")
            - direct(src[:2], counts, mtest[:2], "brier")
        )
        / mtest.sum()
    )
    np.testing.assert_allclose(
        gains, np.ravel(record["sensitivity"]["all_gains"]), atol=1e-8, rtol=0
    )
    for key, curve in [
        ("brier", src),
        ("age_brier", np.r_[older, src[2]]),
        ("oracle_brier", np.r_[[np.average(dst[:2], weights=mtest[:2])] * 2, dst[2]]),
    ]:
        np.testing.assert_allclose(
            direct(curve, dst * mtest, mtest, "brier") / mtest.sum(),
            record["points"][key],
            rtol=0,
            atol=1e-8,
        )

    def loss(q):
        return direct(q, dst[:2] * mtest[:2], mtest[:2], "brier") / sum(mtest[:2])

    np.testing.assert_allclose(
        loss(pool), record["points"]["pooled_brier"], rtol=0, atol=1e-8
    )
    p = record["points"]
    np.testing.assert_allclose(
        p["older_centered"] - p["older_calibration_cost"],
        p["older_best_age"],
        atol=2e-8,
        rtol=0,
    )
    events = [m.event_counts(c, year) for c in panel[1][:2]]
    gap = np.diff(counts / mtest[:2], axis=1)
    out = {
        "test_gap_outer_pp": [float(gap.min()) * 100, float(gap.max()) * 100],
        "events": events,
    }
    for metric in ["brier", "log"]:
        # Bound the independent chart errors, even allowing the age-only estimate
        # to vary separately from the two readings it summarizes.
        x = []
        for a, b, c in product([-0.0001, 0.0001], repeat=3):
            x.extend(
                1000
                * (
                    direct(older + c, counts, mtest[:2], metric)
                    - direct(src[:2] + [a, b], counts, mtest[:2], metric)
                )
                / mtest.sum()
            )
        # If a forecast interval straddles the outcome proportion, also test that optimum.
        p = counts / mtest[:2]
        best = np.clip(p, src[:2] - 0.0001, src[:2] + 0.0001)
        q = np.clip(
            counts.sum(1, keepdims=True) / sum(mtest[:2]), age - 0.0001, age + 0.0001
        )
        for c in [-0.0001, 0.0001]:
            x.extend(
                1000
                * (
                    direct(older + c, counts, mtest[:2], metric)
                    - direct(best, counts, mtest[:2], metric)
                )
                / mtest.sum()
            )
        for a, b in product([-0.0001, 0.0001], repeat=2):
            x.extend(
                1000
                * (
                    direct(q, counts, mtest[:2], metric)
                    - direct(src[:2] + [a, b], counts, mtest[:2], metric)
                )
                / mtest.sum()
            )
        out[metric + "_chart_outer"] = [float(min(x)), float(max(x))]
    return out


def discrete_event_total(curve, year):
    """Independent integer search using only counts either side of each annual interval."""
    times, surv, counts = curve
    total = 0
    prev = 1.0
    for time, value in zip(times, surv, strict=True):
        if time > year:
            break
        h = int(time)
        possible = {
            d
            for r in range(counts[h + 1] + 1, counts[h] + 1)
            for d in range(1, r + 1)
            if abs(prev * (1 - d / r) - value) <= 0.0002
        }
        if len(possible) != 1:
            raise ValueError("Unresolved multiplicity")
        total += possible.pop()
        prev = value
    return total


def shifted_check(panel, year, record):
    """Evaluate a blind-to-individual-labels forecast with known test group mix."""
    lower, upper = np.array(record["sensitivity"]["counts"]).T
    sizes = np.array([c[2][0] for c in panel[1]])
    events = np.array([discrete_event_total(c, year) for c in panel[1][:2]])
    np.testing.assert_equal(sizes[:2] - events, upper)
    src = np.array([m.horizon(c[0], c[1], year)[0] for c in panel[0]])[:2]
    center = np.average(src, weights=sizes[:2])
    counts = np.array(
        list(product(*(range(i, j + 1) for i, j in zip(lower, upper, strict=True))))
    )
    out = {}
    for metric in ("brier", "log"):
        delta = (
            (
                direct(np.full(2, center), counts, sizes[:2], metric)
                - direct(src, counts, sizes[:2], metric)
            )
            * 1000
            / sizes.sum()
        )
        out[metric] = delta.reshape(tuple(upper - lower + 1)).round(8).tolist()
        if metric == "brier":
            w = sizes[0] / sum(sizes[:2])
            d = src[1] - src[0]
            diff = counts[:, 1] / sizes[1] - counts[:, 0] / sizes[0]
            np.testing.assert_allclose(
                delta,
                1000 * w * (1 - w) * d * (2 * diff - d) * sizes[:2].sum() / sizes.sum(),
                atol=1e-10,
            )
    return out
