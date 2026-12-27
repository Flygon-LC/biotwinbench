"""Independent rational checks of the matched-pair bounds and exact shuffle tails."""

from fractions import Fraction as F
from itertools import product
from math import comb


def parts(n, s, k):
    return [comb(s, i) * comb(n - s, k - i) for i in range(min(s, k) + 1)]


def by_count(total, short, events, short_events, pos, pos_short, beta):
    # Only the total number of events among scan positives matters.
    other_pos = pos - pos_short
    low = max(0, short_events - short + pos_short) + max(
        0, events - short_events - (total - short - other_pos)
    )
    high = min(pos_short, short_events) + min(other_pos, events - short_events)
    for i in range(low, high + 1):
        j = events - i
        a, b = parts(pos, pos_short, i), parts(total - pos, short - pos_short, j)
        pmf = [0] * (len(a) + len(b) - 1)
        for x, v in enumerate(a):
            for y, w in enumerate(b):
                pmf[x + y] += v * w
        for z in range(len(pmf) - 2, -1, -1):
            pmf[z] += pmf[z + 1]
        if pmf[0] != comb(pos, i) * comb(total - pos, j):
            raise AssertionError("tail")
        base = F(i * (pos - i), pos) + F(j * (total - pos - j), total - pos)
        drop = 2 * beta * short_events
        for n, s, k in [(pos, pos_short, i), (total - pos, short - pos_short, j)]:
            drop -= beta * F(s, n) * (2 * k + beta * (n - s))
        yield pmf, base, drop


def cap(total, short, events, short_events, u, h, beta):
    # Dual upper bound for the unknown sum of short frequencies over cases.
    best = None
    for u_both, l_both in product(range(u[0] + 1), range(u[1] + 1)):
        both = u_both + l_both
        n = [both, sum(u) - both, sum(h) - both, total - sum(u) - sum(h) + both]
        m = [u_both, u[0] - u_both, h[0] - u_both, short - u[0] - h[0] + u_both]
        active = [(F(y, x), (2 * x - 1) // 5) for x, y in zip(n, m, strict=True) if x]
        if sum(c for _, c in active) < events:
            continue
        # For each possible multiplier t, frequency*r <= t*r + max(freq-t,0)*cap.
        upper = min(
            t * events + sum(max(v - t, 0) * c for v, c in active) for t, _ in active
        )
        gain = 2 * beta * (short_events - upper) - beta**2 * sum(
            F(y * (x - y), x) for x, y in zip(n, m, strict=True) if x
        )
        best = gain if best is None else min(gain, best)
    return best


def audit(r, check):
    trials = [(49, 21, 30, 7), (28, 9, 22, 6)]
    beta = sum(F(e * m - k * n, n + m) for n, e, m, k in trials) / sum(
        F(n * m, n + m) for n, _, m, _ in trials
    )
    check(beta, r["gap"])
    a, b = (282, 69, 51, 23), (387, 99, 86, 35)
    for label, x, y in [
        ("uip", (28, 12), (77, 22)),
        ("honeycombing", (70, 30), (120, 35)),
    ]:
        extreme = F(0)
        smallest = F(1)
        for (left, d, g), (right, f, h) in product(
            by_count(*a, *x, beta), by_count(*b, *y, beta)
        ):
            smallest = min(smallest, (g + h) / (d + f))
            num = sum(
                (w - z) * right[max(58 - i, 0)]
                for i, (w, z) in enumerate(zip(left, left[1:] + [0], strict=True))
                if 58 - i < len(right)
            )
            extreme = max(extreme, F(num, left[0] * right[0]))
        check(100 * smallest, r[label]["relative_min_pct"])
        check(extreme, r[label]["conditional_p_max"])
    strict = cap(*a, (12, 16), (30, 40), beta) + cap(*b, (22, 55), (35, 85), beta)
    check(strict / 669, r["cap"]["strict_below_40_min"])
    if strict <= 0:
        raise AssertionError("no guarantee")
    # Compare squared errors on discordant marker pairs directly. Same marker cancels.
    loss = F(0)
    for cells, (total, short, events, se), u, h in zip(
        r["cap"]["witness"],
        [a, b],
        [(12, 16), (22, 55)],
        [(30, 40), (35, 85)],
        strict=True,
    ):
        for j, totals in enumerate([(short, se), (total - short, events - se)]):
            if any(
                sum(cell[j][k] for cell in cells) != v for k, v in enumerate(totals)
            ):
                raise AssertionError("group")
            if (
                cells[0][j][0] + cells[1][j][0] != u[j]
                or cells[0][j][0] + cells[2][j][0] != h[j]
            ):
                raise AssertionError("features")
        for (s, e), (m, f) in cells:
            if not (0 <= e <= s and 0 <= f <= m and 5 * (e + f) <= 2 * (s + m)):
                raise AssertionError("cap")
            if s + m:
                loss += (beta**2 * s * m - 2 * beta * (e * (m - f) - f * (s - e))) / (
                    s + m
                )
    if loss <= 0:
        raise AssertionError("missing reversal")
    check(-loss / 669, r["cap"]["lower_by_pct"]["40"])
