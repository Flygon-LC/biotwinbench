"""Matched event differences under every compatible allocation for selected scan totals."""

import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_registry import (
    matched_contrast,
    stratified_null,
    within,
)

ROOT = Path(__file__).parent
DIGESTS = {
    "LIMIT.md": "cb35f944d21f9fbea21568aa6d36bb38eb493e1502d0352508e148ad5c6ef3c8",
    "SCANS.md": "1ec20859b716a414397025e16183b495285818960359a5016438d65373270e8e",
    "scans.json": "3416dc159d1338b73aeee1527bcda8d89157bf088f2df00229ce96506c6e5dd7",
}


def rounded(row):
    n, a, b, *features = row
    if any(x[0] + x[2] != k for k, x in zip([a, b], features, strict=True)):
        raise ValueError("scan totals")
    return [
        s
        for s in range(1, n)
        if all(
            2 * abs(100 * z - p * d) <= d
            for v in features
            for z, p, d in [(v[0], v[1], s), (v[2], v[3], n - s)]
        )
    ]


def allocations(sizes, events):
    """All splits of events across one positive and one negative scan group."""
    if (
        sizes.shape != (2, 2)
        or (sizes < 0).any()
        or (events < 0).any()
        or (sizes.sum(0) < events).any()
    ):
        raise ValueError("bad counts")
    lo = np.maximum(0, events - sizes[1])
    hi = np.minimum(sizes[0], events)
    for entry in product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
        yield np.stack([sizes, np.array([entry, events - entry])], axis=-1)


def overlaps(n, u, h, minimum):
    """Rows are both positive, UIP only, honeycombing only, both negative."""
    lo = np.maximum(0, u + h - n) + minimum
    hi = np.minimum(u, h) - minimum
    for z in product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
        yield np.array([z, u - z, h - z, n - u - h + z])


def extreme(sizes, events, slope):
    """For positive slopes, the largest marker frequencies give the least gain."""
    ns = sizes.sum(1)
    if (
        slope <= 0
        or (sizes < 0).any()
        or (events < 0).any()
        or (sizes.sum(0) < events).any()
    ):
        raise ValueError("invalid extremum")
    freq = sizes[:, 0] / np.maximum(1, ns)
    order = np.argsort(-freq)
    used = sizes[order].cumsum(0) - sizes[order]
    counts = np.zeros_like(sizes)
    counts[order] = np.clip(events - used, 0, sizes[order])
    table = np.stack([sizes, counts], axis=-1)
    _, _, c, v = within(table[ns > 0])
    return float(2 * slope * c - slope * slope * v), table.tolist()


def one_flag(total, sizes, slope):
    t = np.array(list(allocations(sizes, total[:, 1])))
    loss, diff, _ = matched_contrast(t, slope)
    _, _, _, variance = within(t[0])
    # Only event totals in scan-positive strata vary under the conditional null.
    ids = np.unique(t[:, 0, :, 1].sum(1), return_index=True)[1]
    null = stratified_null(t[ids])
    return diff, loss, null, variance


def evaluate(cm, dm, cd, ipf):
    for name, h in DIGESTS.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != h:
            raise ValueError(name)
    d = json.loads((ROOT / "scans.json").read_text())
    choices = {k: rounded(v) for k, v in d.items()}
    data = dm.sum(0)
    n = int(data[..., 0].sum())
    e = int(data[..., 1].sum())
    threshold = int(data[:, 0, 1].sum())
    if not all(
        int(row[0, 0]) in choices[key]
        for row, key in zip(data, ["fHP", "uILD"], strict=True)
    ):
        raise ValueError("unreconciled LTL count")
    _, _, cross, var = within(np.stack([v.sum(0) for v in ipf.values()]))
    slope = cross / var
    if not 0 < slope < 1:
        raise ValueError("invalid contrast")
    trial_totals = np.stack([v.sum(0) for v in ipf.values()])
    rng = np.random.default_rng(4502)
    n_arm = trial_totals[..., 0]
    re = rng.binomial(n_arm, trial_totals[..., 1] / n_arm, size=(20000, *n_arm.shape))
    _, _, rc, rv = within(np.stack([np.broadcast_to(n_arm, re.shape), re], axis=-1))
    out = {
        "rounded": choices,
        "gap": slope,
        "fixed_size_bootstrap": np.quantile(rc / rv, [0.025, 0.975]).tolist(),
    }
    scans = np.array([[v[::2] for v in d[key][3:]] for key in ["fHP", "uILD"]])
    for j, label in enumerate(["uip", "honeycombing"]):
        (a, x, p, vx), (b, y, q, vy) = [
            one_flag(row, np.stack([v[j], row[:, 0] - v[j]]), slope)
            for row, v in zip(data, scans, strict=True)
        ]
        ge = np.add.outer(np.arange(p.shape[1]), np.arange(q.shape[1])) >= threshold
        tails = p @ ge.astype(float) @ q.T
        gains = (a[:, None] + b) / (x[:, None] + y)
        ix = np.unravel_index(np.argmax(tails), tails.shape)
        out[label] = {
            "allocations": int(gains.size),
            "gap_upper": slope + (a.min() + b.min()) / (slope * (vx + vy)),
            "reduction_min": (a.min() + b.min()) / n,
            "relative_min_pct": 100 * gains.min(),
            "relative_max_pct": 100 * gains.max(),
            "conditional_p_max": tails[ix],
            "p_max_positive_counts": [int(i) for i in ix],
        }
    for minimum in [0, 5]:
        worst = []
        for row, (u, h) in zip(data, scans, strict=True):
            r = [
                extreme(s, row[:, 1], slope) for s in overlaps(row[:, 0], u, h, minimum)
            ]
            worst.append(min(r))
        delta = sum(x[0] for x in worst)
        out[f"both_{minimum}"] = {
            "reduction_min": delta / n,
            "witness": [x[1] for x in worst],
        }
    for label in ["uip", "honeycombing"]:
        g = out[label]["reduction_min"]
        if g > 0:
            out[label]["relative_lower_pct"] = 100 * g / ((e / n) * (1 - e / n))
    (a, x), (b, y) = [
        cap_curve(row, u, h, slope) for row, (u, h) in zip(data, scans, strict=True)
    ]
    limits = (a + b) / n
    j = int(np.where(limits <= 0)[0][0])
    available = next(i for i, r in enumerate(limits) if r <= 0 and x[i] and y[i])
    out["cap"] = {
        "lower_by_pct": {str(i + 25): r for i, r in enumerate(limits)},
        "first_unresolved": j + 25,
        "first_attained_loss": available + 25,
        "witness": [x[available], y[available]],
    }
    out["cap"]["strict_below_40_min"] = (
        sum(
            cap_curve(row, u, h, slope, strict=True)[0][0]
            for row, (u, h) in zip(data, scans, strict=True)
        )
        / n
    )
    check_possible(cm, dm, cd, out["cap"]["witness"])
    return out


def cap_curve(row, u, h, slope, strict=False):
    """Relax marker quotas only in the negative term. Check the minimizing allocation."""
    sizes = np.array(list(overlaps(row[:, 0], u, h, 0)))
    n = sizes.sum(2)
    freq = sizes[:, :, 0] / n.clip(1)
    order = np.argsort(-freq, axis=1)
    ns = np.take_along_axis(n, order, axis=1)
    s = np.take_along_axis(sizes[:, :, 0], order, axis=1)
    v = (sizes[:, :, 0] * (1 - freq)).sum(1)
    total = int(row[:, 1].sum())
    values = []
    examples = []
    for q in [40] if strict else range(25, 101):
        caps = (ns * q - int(strict)).clip(0) // 100
        allocated = np.clip(total - (caps.cumsum(1) - caps), 0, caps)
        valid = allocated.sum(1) == total
        lower = (
            2 * slope * (row[0, 1] - (s * allocated / ns.clip(1)).sum(1))
            - slope * slope * v
        )
        lower[~valid] = np.inf
        if not valid.any():
            raise ValueError("unachievable cap")
        i = int(lower.argmin())
        values.append(lower[i])
        need = int(row[0, 1])
        a = allocated[i]
        minimum = (a + s[i] - ns[i]).clip(0)
        spare = np.minimum(a, s[i]) - minimum
        k = minimum + np.clip(need - minimum.sum() - (spare.cumsum() - spare), 0, spare)
        if k.sum() != need:
            examples.append(None)
        else:
            split = np.stack((k, a - k), 1)[np.argsort(order[i])]
            examples.append(np.stack((sizes[i], split), axis=-1).tolist())
    return np.array(values), examples


def check_possible(cm, dm, cd, witness):
    """Certificate of feasibility only. Entries are invented integer counts."""
    data = json.loads((ROOT / "possible.json").read_text())
    a = np.array(data["hypothetical"])
    ctd = np.array(data["ctd_sizes"])
    if a.shape != (2, 2, 2, 4, 2, 2) or ctd.shape != (2, 2, 4, 2):
        raise ValueError("certificate shape")
    for v in (a, ctd):
        if v.dtype.kind != "i" or v.min() < 0 or v.max() > 938:
            raise ValueError("count")

    def pair(v):
        return np.stack([v.sum(-1), v[..., 0]], axis=-1)

    total = a.sum(-1).sum(2) + ctd
    checks = [
        (pair(a.sum((2, 3))), cm),
        (pair(a.sum((1, 3))), dm),
        (a.sum((3, 4, 5)), cd),
        (pair(a.sum((0, 1))), witness),
        (ctd.sum((2, 3)), [[114, 18], [119, 18]]),
        (total[:, :, :, 0].sum(2), [[57, 21], [65, 63]]),
        (total[:, :, [0, 1]].sum((2, 3)), [[54, 8], [78, 38]]),
        (total[:, :, [0, 2]].sum((2, 3)), [[75, 22], [121, 56]]),
        (ctd[:, :, [0, 1]].sum((0, 1, 2)), [17, 56]),
        (ctd[:, :, [0, 2]].sum((0, 1, 2)), [20, 64]),
    ]
    for computed, expected in checks:
        if not np.array_equal(computed, expected):
            raise ValueError("infeasible certificate")
