"""Predict aggregate allele associations on unseen chromosomes and at new sites."""

import numpy as np

OUTCOMES = ("adeno", "squamous", "fibrosis")
CONTRASTS = {
    "blood": "zero",
    "combined": "lung",
    "augmented": "background",
    "joint_zero": "zero",
}


def panel(rows):
    """Validate an aligned set of distinct markers, retaining ids for audits."""
    keys = [r[0] for r in rows]
    if (
        not rows
        or len(set(keys)) != len(keys)
        or len({tuple(r[1:3]) for r in rows}) != len(rows)
    ):
        raise ValueError("Empty or repeated markers")
    m = np.asarray([[r[1], *r[4:]] for r in rows], dtype=float)
    if (
        m.shape[1] != 11
        or not np.isfinite(m).all()
        or np.any(m[:, 6::2] <= 0)
        or np.any((m[:, 1] < 0.01 - 1e-10) | (m[:, 1] > 0.5))
        or not np.isin(m[:, 2:4], [0, 1]).all()
        or not np.isin(m[:, 0], np.arange(1, 23)).all()
    ):
        raise ValueError("Invalid blood or disease estimates")
    return m


def design(m, target):
    k = OUTCOMES.index(target)
    y, se = m[:, 5 + 2 * k : 7 + 2 * k].T
    lung = np.delete(m[:, 5::2], k, axis=1)
    tel = m[:, 4]
    z = m[:, 2]
    background = np.column_stack(
        [np.ones(len(m)), lung, z, lung * z[:, None], np.sign(tel), abs(tel), m[:, 1]]
    )
    return (
        y,
        se,
        {
            "blood": tel[:, None],
            "lung": lung,
            "combined": np.column_stack([lung, tel]),
            "background": background,
            "augmented": np.column_stack([background, tel]),
        },
    )


def fit(x, y, se, ridge=False):
    w = se**-2
    if not ridge:
        return np.linalg.lstsq(x / se[:, None], y / se, rcond=None)[0]
    scale = np.sqrt((x * x).mean(axis=0))
    scale[scale == 0] = 1
    z = x / scale
    penalty = np.diag([0.0] + [0.1 * w.sum()] * (x.shape[1] - 1))
    return np.linalg.solve((z.T * w) @ z + penalty, (z.T * w) @ y) / scale


def forecast(train, target, test=None):
    y, se, d = design(train, target)
    if test is None:
        dest = d
        folds = [(train[:, 0] != c, train[:, 0] == c) for c in np.unique(train[:, 0])]
        if len(folds) < 2:
            raise ValueError("Need multiple chromosomes")
    else:
        if not len(test):
            raise ValueError("No test sites")
        dest = design(test, target)[2]
        folds = [(slice(None), slice(None))]
    pred = {"zero": np.zeros(len(dest["blood"]))}
    for name, x in d.items():
        out = np.empty_like(pred["zero"])
        for a, b in folds:
            coef = fit(x[a], y[a], se[a], name in ("background", "augmented"))
            out[b] = dest[name][b] @ coef
        pred[name] = out
    return pred


def block_score(residuals, chrom, draws):
    losses = np.array([np.sum(residuals[chrom == c] ** 2) for c in np.unique(chrom)])
    return np.r_[losses.sum(), losses.sum() - losses, losses[draws].sum(axis=1)]


def summarize(gains, n):
    return {
        "gain": gains[0],
        "minimum_delete": min(gains[1 : n + 1]),
        "range": np.quantile(gains[n + 1 :], [0.025, 0.975]).tolist(),
    }


def randomized(m, seed=261224):
    """Partial regression with a new randomized blood column per fit and draw."""
    y, se, d = design(m, "adeno")
    x = d["lung"] / se[:, None]
    blood = d["blood"] / se[:, None]
    y = y / se
    rng = np.random.default_rng(seed)
    shuffled = blood * rng.choice([-1, 1], size=(len(y), 5000))
    shuffled[:, 0] = blood[:, 0]
    e0 = 0.0
    e1 = np.zeros(shuffled.shape[1])
    for c in np.unique(m[:, 0]):
        tr = m[:, 0] != c
        z = shuffled - x @ np.linalg.lstsq(x[tr], shuffled[tr], rcond=None)[0]
        residual = y - x @ np.linalg.lstsq(x[tr], y[tr], rcond=None)[0]
        denom = np.sum(z[tr] ** 2, axis=0)
        if np.min(denom) <= 0:
            raise ValueError("Degenerate sign check")
        slope = (residual[tr] @ z[tr]) / denom
        e0 += np.sum(residual[~tr] ** 2)
        e1 += np.sum((residual[~tr, None] - slope * z[~tr]) ** 2, axis=0)
    return 100 * (1 - e1[0] / e0), float(np.mean(e1 <= e1[0] + 1e-10))


def score(train, test=None, seed=241226, details=True):
    m = train if test is None else test
    n = len(np.unique(m[:, 0]))
    if n < 2:
        raise ValueError("Too few chromosomes")
    rng = np.random.default_rng(seed)
    draws = rng.integers(n, size=(10000 if details else 1, n))
    data = {"n": len(m), "chromosomes": n}
    gains = {}
    for target in OUTCOMES:
        pred = forecast(train, target, test)
        y, se, _ = design(m, target)
        loss = {
            name: block_score((y - v) / se, m[:, 0], draws) for name, v in pred.items()
        }
        part = {
            "error": {name: v[0] / len(m) for name, v in loss.items()},
            "correct": int((pred["blood"] * y > 0).sum()),
        }
        for a, b in CONTRASTS.items():
            gain = 100 * (1 - loss["combined" if a == "joint_zero" else a] / loss[b])
            if a == "combined":
                gains[target] = gain
            part[a] = summarize(gain, n) if details else gain[0]
        if test is None:
            ty, ts, td = design(train, target)
            part["frozen"] = {
                key: fit(x, ty, ts, key in ("background", "augmented")).tolist()
                for key, x in td.items()
            }
        data[target] = part
    if details:
        data["specificity"] = summarize(gains["adeno"] - gains["squamous"], n)
        for name, k in [("drop_regions", 2), ("drop_palindromes", 3)]:
            data[name] = score(
                train[train[:, k] == 0],
                None if test is None else test[test[:, k] == 0],
                details=False,
            )
        if test is None:
            v, p = randomized(train)
            if not np.isclose(v, gains["adeno"][0], rtol=1e-10, atol=1e-10):
                raise ValueError("Sign test disagreement")
            data["sign_p"] = p
    return data


def decide(results):
    first = results["initial"]
    a = first["adeno"]
    passed = {
        "directions": a["frozen"]["blood"][0] > 0
        and first["fibrosis"]["frozen"]["blood"][0] < 0,
        "specificity": first["specificity"]["range"][0] > 0,
        "sign": first["sign_p"] < 0.05,
    }
    for k in ["blood", "combined", "augmented"]:
        r = a[k]
        passed[k] = (
            r["gain"] >= 5
            and min(
                r["range"][0], r["minimum_delete"], first["drop_regions"]["adeno"][k]
            )
            > 0
        )
    for name, result in results.items():
        passed[name + "_size"] = result["n"] >= 60 and result["chromosomes"] >= 15
        if name != "initial":
            for k in ["combined", "joint_zero"]:
                v = result["adeno"][k]
                passed[name + "_" + k] = min(v["gain"], v["range"][0]) > 0
    return {k: bool(v) for k, v in passed.items()}
