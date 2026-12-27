"""Counterfactual label assignments on other observed chromosome ends."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_repeat import equal_groups, gain, summarize

from .sources import HERE

PLAN = "db9003da24ccc014aff5bd47fa8113fa96c27b8214acfe67abcd2fd61416cfe2"


def controls(assays, marks, chrom, limit):
    first, second = assays
    rows = []
    for k in sorted(first):
        arm, h = k
        if h != "1" or int(arm[3:-1]) == chrom:
            continue
        pair = [k, (arm, "2")]
        if any(p in marks or len(m.get(p, ())) < 3 for p in pair for m in assays):
            continue
        a, b = [first[p][:, 0] for p in pair]
        ca, cb = int(np.sum(a >= limit)), int(np.sum(b >= limit))
        if min(ca, cb) < 3:
            continue
        gap = np.median(second[k][:, 0]) - np.median(second[arm, "2"][:, 0])
        signs = np.sign(
            [0, ca - cb, ca * len(b) - cb * len(a), np.median(a) - np.median(b)]
        )
        rows.append((gap, signs))
    if not rows:
        return np.zeros(14)
    gaps = np.array([g for g, _ in rows])
    direction = np.array([s for _, s in rows])
    return np.r_[
        len(rows),
        np.mean(gaps**2),
        np.mean(direction * gaps[:, None], 0),
        np.mean(direction * np.sign(gaps[:, None]), 0),
        np.full(4, np.mean(gaps != 0)),
    ]


def crossing(zero, full, actual):
    if abs(full - zero) < 1e-12:
        return None
    p = 0.5 + 0.5 * (actual - zero) / (full - zero)
    return p if 0.5 <= p <= 1 else None


def run(d):
    if sha256((HERE / "VISIBILITY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed visibility plan")
    keep = d["controls"][:, 0] > 0
    y, space, group, ctrl = [
        d[k][keep] for k in ("target", "distance", "group", "controls")
    ]
    w = equal_groups(group)
    n = len(w)
    draws = np.random.default_rng(530906).multinomial(n, np.ones(n) / n, size=10000) / n
    err = w @ (y - space) ** 2
    actual = w @ y
    real_mse = w @ (y * y)
    gap = actual.mean()
    realgain = gain(real_mse, err, draws)
    a = {
        "pairs": len(y),
        "samples": n,
        "alternative_comparisons": int(ctrl[:, 0].sum()),
        "real_gain": realgain,
        "real_gap": summarize(actual, draws),
        "positive": summarize(w @ (y > 0), draws),
    }
    ref = w @ ctrl[:, 1]
    for j, k in enumerate(["random", "count", "fraction", "median"]):
        cases = []
        for p in [0.5, 0.75, 1.0]:
            signed = ctrl[:, 2 + j] * (2 * p - 1)
            accuracy = (ctrl[:, 10 + j] + ctrl[:, 6 + j] * (2 * p - 1)) / 2
            mse = ref + w @ (space * space - 2 * space * signed)
            change = gain(ref, mse, draws)
            sg = w @ signed
            contrast = 100 * (
                (draws @ mse) / (draws @ ref) - (draws @ err) / (draws @ real_mse)
            )
            cases.append(
                {
                    "p": p,
                    "gain": change,
                    "gap": summarize(sg, draws),
                    "positive": summarize(w @ accuracy, draws),
                    "real_minus_gap": summarize(actual - sg, draws),
                    "real_minus_gain": [
                        realgain[0] - change[0],
                        *np.percentile(contrast, [2.5, 97.5]).tolist(),
                    ],
                }
            )
        a[k] = {
            "scenarios": cases,
            "p_for_gap": crossing(cases[0]["gap"][0], cases[-1]["gap"][0], gap),
            "p_for_gain": crossing(
                cases[0]["gain"][0], cases[-1]["gain"][0], realgain[0]
            ),
        }
    y = d["target"]
    space = d["distance"]
    w = equal_groups(d["group"])
    draws = np.random.default_rng(530906).multinomial(
        len(w), np.ones(len(w)) / len(w), size=10000
    ) / len(w)
    a["all"] = {
        "perfect_direction": gain(w @ (y**2), w @ ((abs(y) - space) ** 2), draws),
        "vs_906": gain(w @ ((y - 906) ** 2), w @ ((y - space) ** 2), draws),
    }
    return {"plan": PLAN, **a}
