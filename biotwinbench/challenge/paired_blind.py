"""Recover clone heterogeneity from censored phase pairs.

Let Y be batch x observed pair. Y = W P where P has rows (p_i p_j)
on the observed edges. W absorbs the row-specific ascertainment.
For a single clone every observed four-cycle gives a vanishing minor.
Apply those quadratic equations to c'Y, linearizing in Q = cc'. At
rank r(r-1)/2 the entire kernel consists of W^-T D W^-1 with D diagonal:
each of the r pure clones gives one independent solution, exhausting
the null space. This proves uniqueness for any decomposition into at
most r components, assuming full rank of Y. No genericity argument needed.

For a kernel basis Q_k stack columns Q_k Y[:,e] as L(e). Then the
transpose of L(e) inv(L(f)) is W diag(P[:,e]/P[:,f]) W^-1. Shared
neighbors recover every p_i / p_0. Normalization gives operators for
the p_i themselves, so the forecasts need no eigenvector computation.
All rank and residual checks use the released data. See tests for
independent recovery of withheld marginals.
"""

from itertools import combinations, combinations_with_replacement
from math import comb, fsum
from random import Random

from . import Case
from .pol_discovery import _linear, _transpose


def _mul(a, b):
    cols = _transpose(b)
    return [[fsum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def _add(a, b, sign=1):
    return [[x + sign * y for x, y in zip(u, v)] for u, v in zip(a, b)]


def _eye(n):
    return [[int(i == j) for i in range(n)] for j in range(n)]


def _kernel(rows, rank):
    """Full pivoting on rectangular constraints. Reject deficient draws."""
    n = len(rows[0])
    order = list(range(n))
    for k in range(rank):
        _, i, j = max(
            (abs(row[j]), i, j)
            for i, row in enumerate(rows[k:], k)
            for j in range(k, n)
        )
        order[k], order[j] = order[j], order[k]
        rows[k], rows[i] = rows[i], rows[k]
        for row in rows:
            row[k], row[j] = row[j], row[k]
        pivot = rows[k][k]
        if abs(pivot) < 1e-7:
            raise ValueError("Insufficient rank margin for censored pairs")
        v = rows[k] = [x / pivot for x in rows[k]]
        for i in range(k + 1, len(rows)):
            row = rows[i]
            a = row[k]
            for j in range(k + 1, n):
                row[j] -= a * v[j]
    if max(abs(x) for row in rows[rank:] for x in row[rank:]) > 1e-8:
        raise ValueError("Inconsistent pair measurements")
    for free in range(rank, n):
        x = [int(j == free) for j in range(n)]
        for k in reversed(range(rank)):
            x[k] = -fsum(a * b for a, b in zip(rows[k][k + 1 :], x[k + 1 :]))
        yield dict(zip(order, x))


def operators(obs):
    r = len(obs["batches"])
    cols = {
        tuple(pair): col for pair, col in zip(obs["pairs"], _transpose(obs["batches"]))
    }
    terms = list(combinations_with_replacement(range(r), 2))

    def outer(e, f):
        a, b = cols[e], cols[f]
        return [a[i] * b[j] + (a[j] * b[i] if i != j else 0) for i, j in terms]

    equations = []
    for a, b, c, d in combinations(range(11), 4):
        products = [
            outer(e, f)
            for e, f in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c)))
            if e in cols and f in cols
        ]
        for row in products[1:]:
            equations.append([1000 * (x - y) for x, y in zip(row, products[0])])
    qs = []
    for vect in _kernel(equations, r * (r - 1) // 2):
        q = [[0.0] * r for _ in range(r)]
        for k, (i, j) in enumerate(terms):
            q[i][j] = q[j][i] = vect[k]
        qs.append(q)

    def action(i, j):
        v = cols[min(i, j), max(i, j)]
        return [[fsum(a * b for a, b in zip(v, row)) for row in q] for q in qs]

    unit = _eye(r)
    ratios = [unit]
    total = unit
    for i in range(1, 11):
        j = next(
            k for k in range(11) if (0, k) in cols and tuple(sorted((i, k))) in cols
        )
        ratio = _linear(action(0, j), action(i, j))
        total = _add(total, ratio)
        ratios.append(ratio)
    first = _linear(total, unit)
    ps = [_mul(first, ratio) for ratio in ratios]
    # W1 is not necessarily constant: retention probabilities differ by batch.
    w = _linear(_mul(ps[0], ps[3]), [[v] for v in cols[0, 3]])
    if any(v[0] <= 0 for v in w):
        raise ValueError("Invalid batch mass")
    for (i, j), col in cols.items():
        restored = _mul(ps[i], _mul(ps[j], w))
        if any(abs(x[0] - y) > 1e-9 for x, y in zip(restored, col)):
            raise ValueError("Unstable reconstruction")
    return ps, w


def recover(obs):
    ps, w = operators(obs)
    s = _add(*(ps[i] for i in obs["short"]))
    both = _mul(s, s)
    neither_or_one = _add(_eye(len(w)), both, -1)
    # Capped count of double-short pairs. Carry unnormalised posterior weights.
    out = {}
    for i, (batch, tag) in enumerate(obs["queries"]):
        start = _mul(ps[tag], w)
        bins = [start] + [[[0.0]] * len(w) for _ in range(3)]
        for _ in range(46):
            stay = [_mul(neither_or_one, x) for x in bins[:3]]
            up = [_mul(both, x) for x in bins[:3]]
            bins = [
                stay[0],
                _add(stay[1], up[0]),
                _add(stay[2], up[1]),
                _add(bins[3], up[2]),
            ]
        out[f"tag_{i}"] = start[batch][0] / w[batch][0]
        out[f"tail_{i}"] = bins[3][batch][0] / start[batch][0]
    return out


def _normalize(xs):
    mass = fsum(xs)
    return [v / mass for v in xs]


def _generate(rng):
    profiles = [
        _normalize([rng.uniform(0.08, 1) ** 2 for _ in range(11)]) for _ in range(14)
    ]
    weights = []
    for i in range(14):
        xs = [rng.uniform(0.05, 1) for _ in profiles]
        xs[i] += 3
        weights.append(_normalize(xs))
    rng.shuffle(weights)
    pairs = [[i, j] for i, j in combinations(range(11), 2) if 3 <= j - i <= 8]
    rows = [
        _normalize(
            [fsum(w * p[i] * p[j] for w, p in zip(ws, profiles)) for i, j in pairs]
        )
        for ws in weights
    ]
    short = rng.sample(range(11), 2)
    queries = [
        [b, t] for b, t in zip(rng.sample(range(14), 4), rng.sample(range(11), 4))
    ]

    def truth(n):
        probs = [fsum(p[k] for k in short) ** 2 for p in profiles]
        tails = [
            fsum(comb(n, j) * s**j * (1 - s) ** (n - j) for j in range(3, n + 1))
            for s in probs
        ]
        result = {}
        for i, (batch, tag) in enumerate(queries):
            post = [w * p[tag] for w, p in zip(weights[batch], profiles)]
            result[f"tag_{i}"] = fsum(post)
            result[f"tail_{i}"] = fsum(a * b for a, b in zip(post, tails)) / fsum(post)
        return result

    training = []
    for n in (4, 6, 8, 10, 12, 14):
        stats = truth(n)
        training.append([n, [stats[f"tail_{i}"] for i in range(4)]])
    obs = dict(
        batches=rows, pairs=pairs, short=short, queries=queries, small_panels=training
    )
    return obs, truth(46)


PROMPT = (
    "Synthetic replication timing and telomere risk. A batch draws a founder from a batch-specific "
    "mixture of at most 14 shared types in total. Each read independently reports one of 11 phase "
    "bins (0..10) with arbitrary probabilities specific to that founder's type. The instrument "
    "draws two reads on one founder, discards the entire record if their circular separation is "
    "less than 3, and sorts the surviving pair. Each batches row is the conditional distribution "
    "in pairs order, accurate to 1e-14. No retention rates are available. "
    "For zero-based query i with entry [zero-based batch, tag bin], use the original batch before censoring. Report "
    "tag_i, the probability that a single read gives the tag. Given this read, keep that same "
    "founder and draw 92 NEW uncensored reads grouped into 46 disjoint pairs. A pair is affected "
    "if BOTH bins belong to short. Report tail_i, the conditional probability that at least three "
    "pairs are affected. Each small_panels row [n, tails in query order] repeats the assay with "
    "n pairs instead of 46. All probabilities are population quantities. No human prediction."
)


def cases(seed):
    rng = Random(seed)
    for attempt in range(16):
        obs, truth = _generate(rng)
        try:
            replay = recover(obs)
            if not all(abs(replay[k] - v) <= 1e-8 for k, v in truth.items()):
                raise ValueError("Unstable tail recovery")
        except ValueError as exc:
            if attempt == 15:
                raise ValueError("link_b1: no stable tail recovery in 16 attempts") from exc
            continue
        break
    train = [
        ([n], {f"tail_{i}": v for i, v in enumerate(ys)})
        for n, ys in obs["small_panels"]
    ]
    # A pooled predictor ignores the dependence of the two reads on founder type.
    pool = {
        f"tag_{i}": fsum(
            x for x, pair in zip(obs["batches"][b], obs["pairs"]) if t in pair
        )
        / 2
        for i, (b, t) in enumerate(obs["queries"])
    }
    return [
        Case(
            "link_b1",
            "L0_molecular_machinery",
            PROMPT,
            obs,
            truth,
            dict.fromkeys(truth, 1e-5),
            replay,
            pool,
            train,
            [46],
        )
    ]
