"""Outer correlation bounds over every fixed-size subset of one plotted panel."""

import re
from math import sqrt

import numpy as np


def panel(data):
    """Read Figure 2A and a five-bin count from 2B. Keep neither coordinates nor inter-panel joins on disk."""
    squares = re.findall(
        rb"\.81177 \.57255 \.33333 rg\s+([.0-9]+) ([.0-9]+) ([.0-9]+) ([.0-9]+) re",
        data,
    )
    circles = re.findall(
        rb"\.33726 \.47059 \.60784 rg\s+q 1 0 0 1 ([.0-9]+) ([.0-9]+) cm 0 0 m\s+.*? ([-.0-9]+) [-.0-9]+ c",
        data,
    )
    marks = [
        (float(x) + float(w) / 2, float(y) + float(h) / 2) for x, y, w, h in squares
    ]
    marks.extend((float(x) + float(dx), float(y)) for x, y, dx in circles)
    xy = np.array([(x, y) for x, y in marks if x < 240 and y < 710])
    if xy.shape != (273, 2) or round(float(np.corrcoef(xy.T)[0, 1]), 2) != 0.71:
        raise ValueError("Unexpected panel A")
    # Check panel B globally and use only a coarse histogram to constrain subsets. The axes share a scale.
    xy2 = np.array([(x, y) for x, y in marks if 240 < x < 410 and y < 710])
    y2 = xy2[:, 1]
    if len(y2) != 242:
        raise ValueError("Unexpected panel B")
    cuts = []
    heights = np.sort(xy[:, 1])
    radius = round(0.23 * len(xy) / 5)
    for j in range(1, 5):
        mid = round(len(xy) * j / 5)
        i = mid - radius + np.argmax(np.diff(heights)[mid - radius : mid + radius])
        cuts.append((heights[i] + heights[i + 1]) / 2)
    if min(np.min(abs(np.r_[heights, y2] - v)) for v in cuts) <= 0.1:
        raise ValueError("Insufficient margin around a histogram boundary")
    return (
        xy,
        (np.digitize(xy[:, 1], cuts), np.bincount(np.digitize(y2, cuts))),
        float(np.corrcoef(xy2.T)[0, 1]),
    )


def bounds(xy, m, error=0.0, histogram=None):
    """Bound any m-subset, allowing coordinate errors in the original plot units.

    Work in standardized page coordinates. The lower and upper certificates
    bound covariance minus r times the product of within-subset SDs. Centering
    corrections also range over all possible m-subsets. Zero and one are
    fallbacks only for the upper end or when a positive lower bound is proved.
    """
    xy = np.asarray(xy, dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not 2 <= m <= len(xy)
        or not np.isfinite(xy).all()
        or not np.isfinite(error)
        or error < 0
    ):
        raise ValueError("Invalid input")
    sd = xy.std(0)
    if min(sd) <= 0:
        raise ValueError("Constant input")
    x, y = ((xy - xy.mean(0)) / sd).T

    if histogram is None:
        histogram = (np.zeros(len(xy), dtype=int), [m])
    labels, counts = histogram
    groups = [(np.flatnonzero(labels == i), n) for i, n in enumerate(counts)]
    if (
        len(labels) != len(xy)
        or sum(counts) != m
        or any(n <= 0 or n > len(idx) for idx, n in groups)
    ):
        raise ValueError("Incompatible histogram")

    def bottom(v):
        return sum(np.sort(v[idx])[:n].sum() for idx, n in groups) / m

    def maxmean2(v):
        return max(bottom(v) ** 2, bottom(-v) ** 2)

    def variance(v):
        low = bottom(v * v) - maxmean2(v)
        if low <= 0:
            raise ValueError("Cannot certify positive subset variance")
        return low, -bottom(-v * v)

    xl, xh = variance(x)
    yl, yh = variance(y)
    # Perturbation in a centered vector's norm is <= sqrt(m)*error/sd.
    # Unit normalization costs at most twice this divided by the original norm.
    e = error / sd / np.sqrt([xl, yl])
    if max(e) >= 1:
        raise ValueError("Could be constant after perturbation")
    margin = 2 * sum(e)
    # sqrt(u*v) >= a*u+b*v from the two endpoints of the SD ratio.
    lo, hi = sqrt(xl / yh), sqrt(xh / yl)
    a, b = 1 / (lo + hi), lo * hi / (lo + hi)
    neg = maxmean2(sqrt(a) * x - sqrt(b) * y)
    pos = maxmean2(x + y)

    def upper(r):
        # Drop the nonpositive coefficient of (sqrt(a)*mean x + sqrt(b)*mean y)^2.
        return (
            bottom(r * (a * x * x + b * y * y) - x * y)
            - (r / 2 + 1 / (4 * sqrt(a * b))) * neg
        )

    def lower(r):
        # sqrt(u*v) <= (u+v)/2. Drop the nonpositive squared difference of means.
        return bottom(x * y - r * (x * x + y * y) / 2) - (1 - r) * pos / 4

    def endpoint(test, good, bad):
        if test(good) < 1e-12:
            return -1 if good == 0 else 1
        for _ in range(48):
            mid = (good + bad) / 2
            if test(mid) >= 1e-12:
                good = mid
            else:
                bad = mid
        return good

    return (
        max(-1.0, endpoint(lower, 0.0, 1.0) - margin),
        min(1.0, endpoint(upper, 1.0, 0.0) + margin),
    )
