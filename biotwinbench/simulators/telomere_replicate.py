"""Cross-assay readout of a relative telomere state. No intervention parameters."""

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingRegressor

from .telomere_terra import center, split, weights


def relative(v, g):
    """Mid-distribution ranks in a batch. Missing values are neutral."""
    v = np.asarray(v, float)
    z = np.zeros_like(v)
    for i in split(g):
        j = i[np.isfinite(v[i])]
        if j.size:
            z[j] = np.sqrt(12) * ((rankdata(v[j]) - 0.5) / len(j) - 0.5)
    return z


def design(d, context=True, extra=()):
    if any(v not in ("blood", "xblood", "xtumor") for v in extra) or len(
        set(extra)
    ) != len(extra):
        raise ValueError("invalid linked input")
    g = d["g"]
    c = d["cov"]
    if c.shape != (len(g), 8):
        raise ValueError("wrong context")
    a, flag, sex, p, q, w, m, b = c.T
    a, p, q, m, b = [relative(v, g) for v in [a, p, q, m, b]]
    parts = [a, flag, sex, a * a]
    if context:
        parts.extend([p, q, np.where(np.isnan(w), 0.5, w), m, b, m * m, b * b, p * q])
    for k in extra:
        parts.append(relative(d[k], g))
    return center(np.column_stack(parts), g)


def target(d, name):
    if name not in ("tumor", "xtumor", "blood", "xblood"):
        raise ValueError(name)
    if not np.isfinite(d[name]).all():
        raise ValueError("missing label")
    return relative(d[name], d["g"])


def moments(x, y, g):
    z = np.column_stack([x, y])
    return np.stack([z[i].T @ z[i] / len(i) for i in split(g)])


def solve(m, penalty=0.1):
    a = m[..., :-1, :-1].copy()
    diag = np.arange(a.shape[-1])
    a[..., diag, diag] += np.where(
        a[..., diag, diag] > 1e-12, penalty * a[..., diag, diag], 1.0
    )
    return np.linalg.solve(a, m[..., :-1, -1:])[..., 0]


def tree(x, y, g, z, h):
    model = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=2,
        min_samples_leaf=12,
        learning_rate=0.04,
        random_state=149,
    )
    return center(model.fit(x, y, sample_weight=weights(g)).predict(z), h)


def measured_contrast(tumor, comparison, groups):
    """Relative position of a paired difference in log content."""
    if not np.all(np.isfinite([tumor, comparison])) or np.any(
        np.minimum(tumor, comparison) <= 0
    ):
        raise ValueError("paired readout requires positive finite content")
    return relative(np.log(tumor) - np.log(comparison), groups)


def exome_design(d, key):
    # No dependence on the genome readouts. These become scoring targets only.
    extra = {
        "context": (),
        "single": ("xtumor",),
        "pair": ("xtumor", "xblood"),
        "contrast": ("xtumor",),
        "normalized": (),
        "alone": (),
    }[key]
    x = design(d, extra=extra)
    if key in ("contrast", "normalized", "alone"):
        r = measured_contrast(d["xtumor"], d["xblood"], d["g"])
        if key == "alone":
            return r[:, None]
        x = np.column_stack((x, r))
    return x


def donor_design(x, model):
    age, sex, tumor, blood = x.T
    z = [age, age**2, sex, age * sex]
    if model != "age":
        z.extend([tumor, tumor**2])
    if model == "linear":
        z.append(blood)
    if model == "rich":
        z.extend([blood, blood**2, blood * tumor, blood * age])
    return np.column_stack(z)


def donor_readout(x, y, g, z, rho):
    """Fit nuisance terms on other diseases and import a single GTEx loading."""
    from .tissue_telomeres import conditional_weight

    out = {}
    w = weights(g)
    for name in ["age", "tumor", "linear", "rich"]:
        a, b = donor_design(x, name), donor_design(z, name)
        coef = solve(moments(a, y, g).mean(0))
        out[name] = b @ coef
        if name in ("age", "tumor"):
            v = x[:, 3]
            gamma = solve(moments(a, v, g).mean(0))
            ratio = np.sqrt((w @ ((y - a @ coef) ** 2)) / (w @ ((v - a @ gamma) ** 2)))
            r = z[:, 3] - b @ gamma
            link = conditional_weight(rho, 1) * ratio
            out[name + "Plus"] = out[name] + link * r
            if name == "tumor":
                out["fixed"] = out[name] + 0.2 * ratio * r
                out["loading"] = np.full(len(b), link)
    return out


def paired_design(d, key, correction=False):
    """Assay contrasts from the comparison specimen. Never include the genome tumor."""
    a = relative(d["blood"], d["g"])
    b = relative(d["xblood"], d["g"])
    if key == "alone":
        if correction:
            raise ValueError("missing source tumor")
        return (a - b)[:, None]
    extra = ("xtumor",) if correction else ()
    context = design(d, extra=extra)
    cols = {
        "mean": [(a + b) / 2],
        "difference": [(a + b) / 2, a - b],
        "raw": [a, b],
        "same": [a],
        "cross": [b],
    }[key]
    return np.column_stack([context, *cols])
