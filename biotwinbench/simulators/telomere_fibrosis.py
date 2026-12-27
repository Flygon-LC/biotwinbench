"""Transfer a marker's blood assay association into a lung association, by chromosome."""

import numpy as np

MODELS = (
    ("response", "zero"),
    ("response", "background"),
    ("response", "known"),
    ("plus", "background"),
    ("dose", "sign"),
)


def ridge(train, test, y, weight, penalty=1.0):
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (train - center) / scale
    q = (test - center) / scale
    w = weight / weight.mean()
    offset = np.average(z, axis=0, weights=w)
    baseline = np.average(y, weights=w)
    z = z - offset
    b = np.linalg.solve(
        (z.T * w) @ z + penalty * np.eye(z.shape[1]), (z.T * w) @ (y - baseline)
    )
    return baseline + (q - offset) @ b


def project(blood, lung, se, chrom, known, background, penalty=1.0):
    """All arrays use the same allele. Blood points in the expected lung direction."""
    n = len(lung)
    if (
        any(a.shape != (n,) for a in (blood, se, chrom, known, lung))
        or background.shape[0] != n
        or len(set(chrom)) < 2
        or not np.all(np.isfinite(np.column_stack([blood, lung, se, background])))
        or np.any(se <= 0)
    ):
        raise ValueError(
            "Expected finite aligned summaries with positive SE on multiple chromosomes"
        )
    w = se**-2.0
    base = np.column_stack([background, abs(blood), known])
    signed = np.column_stack([base, np.sign(blood)])
    design = {
        "background": base,
        "plus": np.column_stack([base, blood]),
        "sign": signed,
        "dose": np.column_stack([signed, blood]),
    }
    slopes = {}
    p = {k: np.zeros(n) for k in (*design, "response", "known", "zero")}
    for c in np.unique(chrom):
        test = chrom == c
        train = ~test
        for k, x in design.items():
            p[k][test] = ridge(x[train], x[test], lung[train], w[train], penalty)
        for k, allowed in [("response", train), ("known", train & known)]:
            a = blood[allowed]
            den = (w[allowed] * a) @ a
            r = (w[allowed] * a) @ lung[allowed] / den if den > 0 else 0.0
            if k == "response":
                slopes[int(c)] = float(r)
            p[k][test] = blood[test] * r * (known[test] if k == "known" else 1.0)
    return p, slopes


def randomization(blood, lung, se, chrom, rng, n=4999):
    """All signs are reassigned independently. Refit every slope for every draw."""
    signs = rng.integers(0, 2, (n + 1, len(blood)), dtype=np.int8) * 2 - 1
    signs[0] = 1
    score = np.zeros(len(signs))
    b = blood / se
    y = lung / se
    for c in np.unique(chrom):
        mask = chrom == c
        den = b[~mask] @ b[~mask]
        if den <= 0:
            raise ValueError("No information outside one chromosome")
        coef = (signs[:, ~mask] @ (b[~mask] * y[~mask])) / den
        score += np.sum(
            (y[mask] - coef[:, None] * signs[:, mask] * b[mask]) ** 2, axis=1
        )
    return float(
        (1 + np.count_nonzero(score[1:] <= score[0] + 1e-10)) / (n + 1)
    ), float(score[0])


def clinical_fit(x, y, se, test):
    """Through-zero transport on the chosen rows only."""
    return test @ np.linalg.lstsq(x / se[:, None], y / se, rcond=None)[0]


def replication(blood, source, source_se, target, se, c, known, freq):
    """Frozen clinical-to-record transfer, followed by cross-chromosome refits."""
    zero = np.zeros(len(c))

    def fixed(use):
        if not np.any(use):
            return zero.copy()
        return (
            clinical_fit(blood[use, None], source[use], source_se[use], blood[:, None])
            * use
        )

    p = {
        "zero": zero,
        "fixed": fixed(np.ones(len(c), bool)),
        "copy": source.copy(),
        "regional": fixed(known),
    }
    bg = np.column_stack(
        [source, source_se, known, freq, np.log(freq), abs(blood), np.sign(blood)]
    )
    rich = np.column_stack([source, source * known])
    design = {
        "lung": source[:, None],
        "blood": blood[:, None],
        "joint": np.column_stack([source, blood]),
        "stratified": rich,
        "joint_stratified": np.column_stack([rich, blood]),
        "ridge": bg,
        "joint_ridge": np.column_stack([bg, blood]),
    }
    for k, x in design.items():
        p[k] = np.zeros(len(c))
        for g in np.unique(c):
            train = c != g
            if "ridge" in k:
                p[k][~train] = ridge(
                    x[train], x[~train], target[train], se[train] ** -2, 1.0
                )
            else:
                p[k][~train] = clinical_fit(
                    x[train], target[train], se[train], x[~train]
                )
    return p


def conditional_shuffle(blood, source, target, se, c, rng, n=4999):
    """Recompute two weighted slopes after each marker-wise sign flip."""
    b, x, y = blood / se, source / se, target / se
    signs = rng.integers(0, 2, (n + 1, len(b)), dtype=np.int8) * 2 - 1
    signs[0] = 1
    f = signs * b
    score = np.zeros(n + 1)
    for g in np.unique(c):
        t = c != g
        xx = x[t] @ x[t]
        xy = x[t] @ y[t]
        bx = f[:, t] @ x[t]
        by = f[:, t] @ y[t]
        residual = b[t] @ b[t] - bx**2 / xx
        if np.any(residual <= 1e-12):
            raise ValueError("Collinear exposures")
        slope = (by - bx * xy / xx) / residual
        fit = (xy - bx * slope) / xx
        score += np.sum(
            (x[~t] * fit[:, None] + f[:, ~t] * slope[:, None] - y[~t]) ** 2, axis=1
        )
    return float(
        (1 + np.count_nonzero(score[1:] <= score[0] + 1e-10)) / (n + 1)
    ), float(score[0])


def external(train, new):
    """Fix all coefficients on the first panel. No target outcome on new sites."""
    b, s, t, y, se, known, f = train
    x, source, source_se, region, freq = new

    def features(a, err, k, m, q):
        return np.column_stack([a, err, k, m, np.log(m), abs(q), np.sign(q)])

    bg = features(s, t, known, f, b)
    test = features(source, source_se, region, freq, x)
    sk = np.column_stack([s, s * known])
    ns = np.column_stack([source, source * region])

    def project(u, v):
        return clinical_fit(u, y, se, v)

    return {
        "zero": np.zeros(len(x)),
        "half": source / 2,
        "blood": project(b[:, None], x[:, None]),
        "lung": project(s[:, None], source[:, None]),
        "joint": project(np.column_stack([s, b]), np.column_stack([source, x])),
        "stratified": project(sk, ns),
        "joint_stratified": project(np.column_stack([sk, b]), np.column_stack([ns, x])),
        "ridge": ridge(bg, test, y, se**-2),
        "joint_ridge": ridge(
            np.column_stack([bg, b]), np.column_stack([test, x]), y, se**-2
        ),
    }
