"""Bound the sign of transfer-error derivatives over closed exponent intervals.

Fixed point integer endpoints, rounded out. The inputs (including weights) are
the exact binary floating-point numbers passed by the caller. This bounds the
mathematical model on those inputs, not their experimental uncertainty.
"""

from collections import namedtuple
from decimal import Decimal, localcontext
from math import isqrt

S = 1 << 96
ONE = (S, S)
Term = namedtuple("Term", "a b log start end")


def box(x):
    n, d = x.as_integer_ratio()
    return n * S // d, -((-n * S) // d)


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def sub(x, y):
    return x[0] - y[1], x[1] - y[0]


def mul(x, y):
    v = (x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1])
    return min(v) // S, -(-max(v) // S)


def mid(x, y):
    # v^((p+q)/2) is the geometric mean of the two endpoint values.
    return isqrt(x[0] * y[0]), isqrt(x[1] * y[1]) + 1


def terms(d):
    totals = {}
    for (t, s), y, w in zip(d.x[:, :2], d.y, d.w, strict=True):
        if min(t, s, w) <= 0:
            raise ValueError("Positive durations, speeds and weights required")
        a, b = totals.get(s, ((0, 0), (0, 0)))
        wt = mul(box(w), box(t))
        totals[s] = add(a, mul(wt, box(y))), add(b, mul(wt, box(t)))
    rows = []
    with localcontext() as ctx:
        ctx.prec = 42
        for speed, (a, b) in totals.items():
            # Decimal.ln is correctly rounded. Include adjacent values on both sides.
            v = Decimal.from_float(float(speed)).ln()
            log = (box(v.next_minus())[0], box(v.next_plus())[1])
            rows.append(Term(a, b, log, ONE, box(speed)))
    return rows


def sums(rows):
    a = b = da = db = (0, 0)
    for u, v, log, start, end in rows:
        p = min(start[0], end[0]), max(start[1], end[1])
        x = mul(u, p)
        y = mul(v, mul(p, p))
        a, b = add(a, x), add(b, y)
        da = add(da, mul(log, x))
        db = add(db, mul(log, add(y, y)))
    return a, b, da, db


def derivative(train, test):
    # b^3 times d(error)/dp. The denominator b^3 is strictly positive.
    a, b, da, db = sums(train)
    c, d, dc, dd = sums(test)
    if b[0] <= 0:
        raise ValueError("Degenerate denominator")
    first = mul(sub(mul(da, b), mul(a, db)), sub(mul(a, d), mul(b, c)))
    second = mul(mul(a, b), sub(mul(a, dd), mul(add(b, b), dc)))
    return add(add(first, first), second)


def split(rows):
    left, right = [], []
    for u, v, log, start, end in rows:
        middle = mid(start, end)
        left.append(Term(u, v, log, start, middle))
        right.append(Term(u, v, log, middle, end))
    return left, right


def bound(a, b, limit=14):
    stack = [(terms(a), terms(b), 0)]
    counts = [0, 0, 0]
    depth = 0
    while stack:
        x, y, i = stack.pop()
        lo, hi = derivative(x, y)
        depth = max(depth, i)
        if lo > 0:
            counts[0] += 1
        elif hi < 0:
            counts[1] += 1
        elif i == limit:
            counts[2] += 1
        else:
            stack.extend((l, r, i + 1) for l, r in zip(split(x), split(y), strict=True))
    return {
        "increasing": counts[1] == counts[2] == 0,
        "positive": counts[0],
        "negative": counts[1],
        "unresolved": counts[2],
        "depth": depth,
    }
