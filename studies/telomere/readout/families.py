"""A pair of assays as a template for repeated observations in twins."""

import io
import warnings
from collections import defaultdict
from dataclasses import dataclass
from math import comb

import numpy as np

from biotwinbench.simulators.telomere_readout import forecast, grouped, mixture_bounds

from .assay import gain, limits


@dataclass(frozen=True, repr=False)
class Series:
    family: np.ndarray
    trend: np.ndarray
    history: np.ndarray
    target: np.ndarray
    later: np.ndarray
    weight: np.ndarray


def select(people, same_wave=False):
    a, b = people
    draws = np.asarray(
        [
            [x, y]
            for x in a
            for y in b
            if abs(round(x[0] - y[0], 3)) <= 1 and (not same_wave or x[2] == y[2])
        ]
    )
    if len(draws) < 2:
        return []
    if (np.diff(draws[:2, :, 0], axis=0) <= 0).any():
        raise ValueError("Ambiguous matched draws")
    start = max(draws[1, :, 0])
    rows = []
    for k, p in enumerate(people):
        future = p[np.round(p[:, 0] - start, 3) > 1]
        if not len(future):
            continue
        target = future[0]
        old, now = draws[:2, k]
        trend = [
            now[0],
            now[1],
            now[0] - old[0],
            target[0] - now[0],
            old[2],
            now[2],
            target[2],
        ]
        history = np.log(np.r_[draws[:2, k, 3], draws[:2, 1 - k, 3]])
        rows.append((trend, history, np.log(target[3]), target[0]))
    return rows


def load(blob, same_wave=False):
    from openpyxl import load_workbook

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        book = load_workbook(io.BytesIO(blob), read_only=True, data_only=True)
    data = defaultdict(lambda: defaultdict(list))
    try:
        sheet = book.active
        sheet.reset_dimensions()
        rows = sheet.iter_rows(max_col=7, values_only=True)
        if list(next(rows))[1:] != [
            "id",
            "twin_pair_id",
            "measurement",
            "sex",
            "age",
            "telomere",
        ]:
            raise ValueError("Unexpected SATSA header")
        for _, who, family, wave, sex, age, ts in rows:
            if ts is not None:
                data[family][who].append([age, {"women": 1, "men": 0}[sex], wave, ts])
    finally:
        book.close()
    result = []
    count = 0
    for pair in data.values():
        if len(pair) != 2:
            continue
        people = [np.array(sorted(a), float) for a in pair.values()]
        for a in people:
            if (
                not np.isfinite(a).all()
                or (a[:, 3] <= 0).any()
                or (np.diff(a[:, [0, 2]], axis=0) <= 0).any()
            ):
                raise ValueError("Invalid chronology")
        chosen = select(people, same_wave)
        if chosen:
            result.extend((count, *row, 1 / len(chosen)) for row in chosen)
            count += 1
    if count != (95 if same_wave else 100):
        raise ValueError("Unexpected family count")
    return Series(*(np.asarray(x) for x in zip(*result, strict=True)))


def estimate(d, x, reps, group=None):
    f = d.family if group is None else group
    m = grouped(x, d.target, f, d.weight)
    total = np.einsum("...f,fij->...ij", reps, m)
    train = total[..., None, :, :] - m[f] * reps[..., f, None, None]
    return forecast(x, train)


def errors(d, features, count):
    loss = {}
    for k, x in features.items():
        pred = estimate(d, x, count)
        loss[k] = np.average(
            (pred - d.target) ** 2, weights=d.weight * count[..., d.family], axis=-1
        )
    return loss


def gap(d, forecasts):
    left = np.where(np.diff(d.family) == 0)[0]
    a = left[np.abs(np.round(d.later[left] - d.later[left + 1], 3)) <= 1]
    delta = d.target[a] - d.target[a + 1]
    out = {}
    for name, v in forecasts.items():
        predicted = v[a] - v[a + 1]
        positive = int((delta * predicted > 0).sum())
        n = int((delta * predicted != 0).sum())
        out[name] = {
            "correct": positive,
            "ties": len(a) - n,
            "sign_p": sum(comb(n, i) for i in range(positive, n + 1)) / 2**n,
            "rmse": np.mean((delta - predicted) ** 2) ** 0.5,
        }
    return {"n": len(a), "always_tie": np.mean(delta**2) ** 0.5, "scores": out}


def matched(d, alpha, width=2):
    # Form same-sex blocks of 2 (last 3 when odd) in age order.
    # Hold out the entire block, so no shifted family's readings enter training.
    f = d.family
    first = np.unique(f, return_index=True)[1]
    groups = []
    for gender in (0, 1):
        ids = first[d.trend[first, 1] == gender]
        ids = ids[np.argsort(d.trend[ids, 0], kind="stable")]
        while len(ids) > width + 1:
            groups.append(f[ids[:width]])
            ids = ids[width:]
        groups.append(f[ids])
    block = np.empty(len(first), int)
    for j, g in enumerate(groups):
        block[g] = j
    rng = np.random.default_rng(78)

    def loss(other):
        x = np.column_stack(
            [d.trend, alpha * d.history[:, :2].mean(1) + (1 - alpha) * other]
        )
        pred = estimate(d, x, np.ones(len(groups)), block[f])
        return np.average((pred - d.target) ** 2, weights=d.weight)

    actual = loss(d.history[:, 2:].mean(1))
    blocked = {}
    for key, v in {
        "own_mean": d.history[:, :2].mean(1),
        "own_free": d.history[:, :2],
        "latest": d.history[:, 1],
    }.items():
        p = estimate(d, np.column_stack((d.trend, v)), np.ones(len(groups)), block[f])
        blocked[key] = np.average((p - d.target) ** 2, weights=d.weight)
    shifted = []
    assignments = set()
    gaps = []
    for _ in range(500):
        partner = np.empty(len(first), int)
        for ids in groups:
            if width == 2:
                partner[ids] = np.roll(ids, rng.choice([-1, 1]))
            else:
                # Random cycles exchange whole histories. No family maps to itself.
                order = rng.permutation(ids)
                partner[order] = np.roll(order, 1)
        assignments.add(tuple(partner))
        gaps.extend(abs(d.trend[first, 0] - d.trend[first[partner], 0]))
        # Each family supplies both histories, even when only one twin returns.
        history = d.history[first].reshape(-1, 2, 2).mean(-1)
        orientation = rng.integers(2, size=len(first))
        slot = (np.arange(len(f)) - first[f] + orientation[f]) % 2
        shifted.append(loss(history[partner[f], slot]))
    return {
        "groups": len(groups),
        "distinct_assignments": len(assignments),
        "age_gap_median_max": [np.median(gaps), max(gaps)],
        "no_partner_mse": blocked,
        "actual": actual,
        "shifted_median": np.median(shifted),
        "as_good": int((np.array(shifted) <= actual).sum()),
        "rotations": len(shifted),
    }


def time_audit(d, alpha):
    own, other = d.history[:, :2], d.history[:, 2:]
    both = alpha * own + (1 - alpha) * other
    features = {
        "own": own,
        "last": own[:, 1],
        "mix": both,
        "blend": both.mean(1),
        "recent_mix": both[:, 1],
        "equal": (own + other) / 2,
        "all": d.history,
    }
    n = int(np.max(d.family) + 1)
    xx = {k: np.column_stack((d.trend, x)) for k, x in features.items()}
    pred = {k: estimate(d, x, np.ones(n)) for k, x in xx.items()}
    loss = {
        k: np.average((v - d.target) ** 2, weights=d.weight) for k, v in pred.items()
    }
    rng = np.random.default_rng(571)
    draws = rng.multinomial(n, np.ones(n) / n, size=1000)
    samples = [errors(d, xx, g) for g in np.array_split(draws, 25)]
    eb = {k: np.concatenate([s[k] for s in samples]) for k in xx}
    return {
        "families": n,
        "n": len(d.family),
        "mse": loss,
        "relative_to_own": {
            k: [gain(v, loss["own"]), limits(gain(eb[k], eb["own"]))]
            for k, v in loss.items()
        },
        "envelopes": {
            k: mixture_bounds(d.target, pred["own"], pred[k], d.weight)
            for k in ("blend", "mix", "all")
        },
    }


def analyze(blob, weights):
    d = load(blob)
    m = len(np.unique(d.family))
    x = d.history
    own = x[:, :2].mean(1)
    other = x[:, 2:].mean(1)
    a = weights["both"]["own"]

    def blend(alpha):
        return alpha * own + (1 - alpha) * other

    histories = {
        "latest": x[:, 1],
        "own_mean": own,
        "own": x[:, :2],
        "family": blend(0.5),
        "both": x,
        "blend": blend(a),
        "reverse": blend(1 - a),
        "MZ": blend(weights["MZ"]["own"]),
        "DZ": blend(weights["DZ"]["own"]),
    }

    def add(trend):
        return {name: np.column_stack((trend, v)) for name, v in histories.items()}

    features = add(d.trend)
    single = np.ones(m)
    main = errors(d, features, single)
    control = errors(d, add(d.trend[:, :4]), single)
    rng = np.random.default_rng(567)
    draws = rng.multinomial(m, np.ones(m) / m, size=1000)
    parts = [errors(d, features, batch) for batch in np.array_split(draws, 25)]
    boot = {k: np.concatenate([b[k] for b in parts]) for k in main}
    forecasts = {k: estimate(d, v, single) for k, v in features.items()}
    within = gap(d, {**forecasts, "unfitted_mean": own, "unfitted_latest": x[:, 1]})
    comparisons = {}
    for k in main:
        comparisons[k] = {
            "reduction": gain(main["blend"], main[k]),
            "interval": limits(gain(boot["blend"], boot[k])),
            "without_wave": gain(control["blend"], control[k]),
        }
    return {
        "n": len(x),
        "families": m,
        "years": np.percentile(d.trend[:, 3], [0, 50, 100]),
        "rmse": {k: v**0.5 for k, v in main.items()},
        "comparisons": comparisons,
        "order": within,
        "matched": matched(d, a),
        "other_matches": matched(d, a, 6),
        "time_audit": time_audit(d, a),
        "same_wave": time_audit(load(blob, True), a),
        "passed": bool(
            all(comparisons[k]["interval"][0] > 0 for k in ("family", "own"))
            and within["scores"]["blend"]["sign_p"] < 0.05
        ),
    }
