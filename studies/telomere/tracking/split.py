"""Compare pooled and separately estimated within-assay coefficients."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_tracking import ridge
from biotwinbench.simulators.tissue_telomeres import Calibration, pooled_correlation
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.tissues.sources import load as load_gtex
from studies.telomere.tissues.sources import verify

from .batch import FILE, FILES, METHODS, compare, fit, joint_matrix, load
from .evaluate import HERE

PLAN = "c7a0a36b7561dc16d9bc1814fed7eca465ff5621f80d85e1a2be4a4ef3097dbf"


def means(a, g):
    out = np.empty(a.shape, float)
    for k in np.unique(g):
        out[g == k] = a[g == k].mean(axis=0)
    return out


def split_fit(z, x, y, g, held, rho):
    tr = g != held
    h = ~tr
    base = ridge(z[tr], y[tr], z, [0.1])[:, 0]
    err = y[tr] - base[tr]
    source = x - ridge(z[tr], x[tr], z, [0.1])[:, 0]
    common = means(source, g)
    unique = source - common
    shift = common[h] * ((common[tr] @ err) / (common[tr] @ common[tr]))
    unit = unique[h] * np.linalg.norm(err) / np.linalg.norm(source[tr])
    free = (unique[tr] @ err) / (unique[tr] @ unique[tr])
    out = {
        "batch": base[h] + shift,
        "corrected": base[h] + shift + unit * rho,
        "free": base[h] + shift + unique[h] * free,
    }
    full = np.c_[z, x]
    more = np.c_[z, means(full, g)]
    for key, design in (
        ("local", z),
        ("joint", full),
        ("averages", more),
        ("extended", np.c_[more, x]),
    ):
        for q in (False, True):
            out[key + ("2" if q else "")] = fit(design, y, g, held, q)
    # Center only training outcomes. Never compute the held group's outcome mean.
    centered = np.zeros(len(y))
    centered[tr] = y[tr] - means(y[tr], g[tr])
    for k, a in (("within", z), ("linked", full)):
        out[k] = fit(a - means(a, g), centered, g, held, False)
    # Every row in a held group sees the same model. Evaluate its response to
    # every available source reading. The mean over all assignments is exact.
    matrix = joint_matrix(z, x, y, g, held)
    np.testing.assert_allclose(matrix.diagonal(), out["joint"], atol=1e-10)
    return out, matrix


def panel(z, x, y, g, family, rho):
    if any(len(np.unique(g[family == k])) != 1 for k in np.unique(family)):
        raise ValueError("Family crosses groups")
    preds = {}
    random = np.empty(len(y))
    for k in np.unique(g):
        h = g == k
        d, perm = split_fit(z, x, y, g, k, rho)
        random[h] = ((perm - y[h, None]) ** 2).mean(1)
        for name, a in d.items():
            preds.setdefault(name, np.empty(len(y)))[h] = a
    pairs = np.where(np.triu((g[:, None] == g) & (family[:, None] != family), 1))
    extra = [("extended", "averages"), ("extended2", "averages2"), ("free", "batch")]
    contrasts = compare(y, preds, g, pairs, [*extra, ("linked", "within")])
    for k in ("linked", "within"):
        del preds[k]
    direct = compare(y, preds, g, None, extra)
    m = direct["mse"]
    return {
        "person": direct,
        "difference": contrasts,
        "shuffled_mse": random.mean(),
        "shuffled_gain": 100 * (1 - random.mean() / m["local"]),
        "retained": 100 * (m["local"] - random.mean()) / (m["local"] - m["joint"]),
    }


def study(folder):
    if hashlib.sha256((HERE / "SPLIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    train, _, _ = load_gtex(folder)
    rho = pooled_correlation(Calibration.fit(train, True), train)
    path = verify(folder, False, FILES) / FILE
    z, g, family, signals = load(path)
    a, b, c, adjusted = load(path, True)
    for s, t in zip((a, b, c), (z, g, family), strict=True):
        np.testing.assert_array_equal(s, t)
    _, first = np.unique(family, return_index=True)
    out = {}
    for k, v in [
        *zip(METHODS, signals, strict=True),
        ("adjusted", adjusted[0]),
        ("families", signals[0]),
    ]:
        j = first if k == "families" else np.arange(len(g))
        out[k] = {
            name: panel(z[j], v[1 - i, j], v[i, j], g[j], family[j], rho)
            for name, i in (("blood", 0), ("cheek", 1))
        }
    return {"plan": PLAN, "rho": rho, **out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = json.dumps(clean(study(o.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "split.json"
    if o.check:
        if path.read_text() != body:
            raise SystemExit("Assay decomposition changed")
        print("Assay decomposition matches.")
    else:
        path.write_text(body)
