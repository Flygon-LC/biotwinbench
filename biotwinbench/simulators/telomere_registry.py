"""Grouped observation layer for a two-state blood marker. No individual records."""

from itertools import product

import numpy as np
from scipy.stats import hypergeom


def valid(a):
    return (a[..., 1] >= 0) & (a[..., 0] >= a[..., 1])


def counts(a):
    x = np.asarray(a)
    if (
        x.shape[-1:] != (2,)
        or not np.issubdtype(x.dtype, np.integer)
        or not valid(x).all()
    ):
        raise ValueError("expected integer (size, events) cells")
    return x


def rates(c):
    a = counts(c)
    return (a[..., 1] + 0.5) / (a[..., 0] + 1)


def loss(c, p, log=False):
    """Sum over last group dimension. Zero-sized cells contribute no loss."""
    a = counts(c)
    n, e = a[..., 0], a[..., 1]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or (n.sum(-1) == 0).any():
        raise ValueError("invalid forecast or denominator")
    if log:
        if np.any((p == 0) | (p == 1)):
            raise ValueError("log loss requires interior forecasts")
        total = -e * np.log(p) - (n - e) * np.log1p(-p)
    else:
        total = e * (1 - p) ** 2 + (n - e) * p**2
    return total.sum(-1) / n.sum(-1)


def complete(cm, dm, cd):
    """Enumerate one exposure block by feasible free coordinates, without microdata."""
    a, b = counts(cm), counts(dm)
    n = np.asarray(cd)
    if (
        a.shape != (2, 2, 2)
        or b.shape != a.shape
        or n.shape != (2, 2)
        or not np.issubdtype(n.dtype, np.integer)
        or (n < 0).any()
        or not np.array_equal(a.sum(0), b.sum(0))
        or not np.array_equal(a[:, :, 0].sum(1), n.sum(1))
        or not np.array_equal(b[:, :, 0].sum(1), n.sum(0))
    ):
        raise ValueError("inconsistent margins")

    # For each marker, solve the 2x2 lab by diagnosis table given its top-left entry.
    def fill(z, u, v):
        return np.array([[z, u[0] - z], [v[0] - z, u[1] - v[0] + z]])

    out = []
    for short in range(n[0, 0] + 1):
        sizes = fill(short, a[:, 0, 0], b[:, 0, 0])
        if np.any(sizes < 0) or np.any(sizes > n):
            continue
        choices = []
        for j, s in enumerate([sizes, n - sizes]):
            acceptable = []
            for k in range(s[0, 0] + 1):
                event = fill(k, a[:, j, 1], b[:, j, 1])
                if np.all((event >= 0) & (event <= s)):
                    acceptable.append(k)
            choices.append(acceptable)
        out.extend((short, p, q) for p, q in product(*choices))
    if not out:
        raise ValueError("no feasible table")
    return np.array(out)


def combine(first, second):
    """Unique sums by exact Boolean polynomial convolution in three dimensions."""
    from scipy.signal import fftconvolve

    def indicator(a):
        g = np.zeros(a.max(0) + 1)
        g[tuple(a.T)] = 1
        return g

    sums = fftconvolve(indicator(first), indicator(second))
    multiplicity = np.rint(sums).astype(int)
    if (
        np.max(abs(multiplicity - sums)) > 1e-5
        or multiplicity.min() < 0
        or multiplicity.sum() != len(first) * len(second)
    ):
        raise ArithmeticError("convolution")
    return np.argwhere(multiplicity > 0)


def restore(free, cm, dm, cd):
    """Shape (table, lab, diagnosis, marker, size/event)."""
    s, e, f = np.asarray(free).T
    first = np.stack((s, e, cd[0, 0] - s, f), axis=1).reshape(-1, 2, 2)
    row = np.stack((first, cm[0] - first), axis=1)
    result = np.stack((row, dm - row), axis=1)
    if (
        not valid(result).all()
        or np.any(result.sum(2) != cm)
        or np.any(result.sum(1) != dm)
        or np.any(result[..., 0].sum(3) != cd)
    ):
        raise ValueError("bad reconstruction")
    return result


def conditional_tail(tables):
    """Exact one-sided probability with marker counts fixed within diagnosis."""
    n = tables[..., 0].sum(2)
    e = tables[..., 1].sum(2)
    s = tables[:, :, 0, 0]
    obs = tables[:, :, 0, 1].sum(1)
    if (
        not np.all(n == n[0])
        or not np.all(obs == obs[0])
        or not np.all(e.sum(1) == e[0].sum())
        or not np.all(s.sum(1) == s[0].sum())
    ):
        raise ValueError("incompatible margins")
    _key, inv = np.unique(
        np.column_stack([s[:, 0], e[:, 0]]), axis=0, return_inverse=True
    )
    x = np.arange(obs[0] + 1)
    # Sum probabilities at k short events plus the upper tail for k > observed.
    i = np.unique(inv, return_index=True)[1]
    p = hypergeom.pmf(x, n[0, 0], e[i, 0, None], s[i, 0, None])
    q = hypergeom.sf(obs[0] - x - 1, n[0, 1], e[i, 1, None], s[i, 1, None])
    return ((p * q).sum(1) + hypergeom.sf(obs[0], n[0, 0], e[i, 0], s[i, 0]))[inv]


def first_change(c, p, base, swap):
    """Minimum missing events or discordant pair exchanges needed to lose a gain."""
    if loss(c, p) >= loss(c, base):
        return 0
    direction = int(p[1] > p[0])
    for j in [1 - direction] if swap else [1 - direction, direction]:
        num = c[j, 0] - c[j, 1]
        if swap:
            num = min(num, c[1 - j, 1])
        t = np.tile(c, (num, 1, 1))
        t[:, j, 1] += np.arange(1, num + 1)
        if swap:
            t[:, 1 - j, 1] -= np.arange(1, num + 1)
        hits = np.flatnonzero(loss(t, p) >= loss(t, base))
        if hits.size:
            return int(hits[0] + 1)
    return None


def within(t):
    """Sums of products about stratum means. The first marker level is short."""
    t = counts(t)
    n, e = t.sum(-2).transpose((-1, *range(t.ndim - 2)))
    s = t[..., 0, 0]
    if np.any(n == 0):
        raise ValueError("empty stratum")
    freq = s / n
    return e / n, freq, (t[..., 0, 1] - freq * e).sum(-1), (s * (1 - freq)).sum(-1)


def shared_fit(train, slope=None):
    mu, freq, c, v = within(train)
    if slope is None:
        if (v <= 0).any():
            raise ValueError("constant marker within groups")
        slope = c / v
    changes = np.array([1.0, 0.0]) - freq[..., None]
    return mu[..., None] + np.asarray(slope)[..., None, None] * changes


def stratified_null(t):
    """Distribution of total short-group events conditional on n, events and short totals."""
    n, e = counts(t).sum(-2).transpose(2, 0, 1)
    s = t[..., 0, 0]
    if not np.all(n == n[0]) or not np.all(e.sum(-1) == e[0].sum()):
        raise ValueError("unequal strata")
    law = np.ones((len(n), 1))
    for k, size in enumerate(n[0]):
        grid, idx = np.unique(
            np.stack([e[:, k], s[:, k]], axis=1), axis=0, return_inverse=True
        )
        m = int(np.min(grid, axis=1).max())
        pmf = hypergeom.pmf(np.arange(m + 1), size, grid[:, 0, None], grid[:, 1, None])[
            idx
        ]
        nxt = np.zeros((len(n), law.shape[1] + m))
        for j in range(m + 1):
            nxt[:, j : j + law.shape[1]] += pmf[:, j, None] * law
        law = nxt
    if not np.allclose(law.sum(1), 1, atol=1e-12, rtol=0):
        raise ArithmeticError("null mass")
    return law


def matched_contrast(t, gap):
    """Sum squared errors of within-group event differences, weighting pairs by 1/group size.

    A group's constant forecast cancels. Short minus other receives the externally
    fitted gap. Return the tied model's loss, reduction, and the upper end of
    the interval of strictly beneficial positive gaps (zero if none).
    """
    t = counts(t)
    if t.ndim < 3 or t.shape[-2] != 2 or not np.isscalar(gap) or not 0 <= gap <= 1:
        raise ValueError("two marker categories and a probability difference required")
    mean, _, cross, spread = within(t)
    base = (t[..., 1].sum(-1) * (1 - mean)).sum(-1)
    upper = np.divide(2 * cross, spread, out=np.zeros_like(spread), where=spread > 0)
    return base, 2 * gap * cross - gap**2 * spread, np.maximum(upper, 0)
