"""Second numeric route from the same aligned matrices to the main scores."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from biotwinbench.simulators.telomere_adjacent import GENES, MODULES, POL, SHELTER

from .evaluate import HERE, load, subjects
from .replicate import FP, PINS, RC, matrix
from .sources import read, verify
from .within import EXTRA, NEW, PARTNERS, PIN


def manual(v):
    # Empirical mid-ranks obtained by counting, independently of scipy.stats.
    out = []
    for side in (0, 1):
        d = {}
        for j, g in enumerate(GENES):
            u = v[:, side, j]
            ref = np.sort(u)
            r = np.searchsorted(ref, u) + np.searchsorted(ref, u, side="right")
            d[g] = (r - r.mean()) / (r.std() or 1)
        out.append(d)
    return out


def cols(d, genes):
    return np.column_stack([d[g] for g in genes])


def block(d):
    return np.column_stack([cols(d, m).mean(1) for m in MODULES])


def scale(x, y):
    return (x - x.mean(0)) / x.std(0), (y - x.mean(0)) / x.std(0)


def design_matrix(d, g, paired):
    t, n = d
    tumor = cols(t, [k for k in SHELTER + POL if k != g])
    normal = cols(n, POL) if g in POL else cols(n, POL).mean(1)
    if g in SHELTER:
        tumor = np.c_[tumor[:, :5], tumor[:, 5:].mean(1)]
    a = np.c_[block(t), tumor, block(n), normal]
    return np.c_[a, cols(n, SHELTER)] if paired else a


def check_rna(raw, observed):
    src, test = map(manual, raw)
    for label, genes in [("shelterin", SHELTER), ("polymerase", POL)]:
        for key in ["context", "paired"]:
            scores = []
            for g in genes:
                x, z = scale(
                    *(design_matrix(d, g, key == "paired") for d in (src, test))
                )
                u = np.vstack((x, np.eye(x.shape[1]) * np.sqrt(0.1 * len(x))))
                b = np.linalg.lstsq(
                    u, np.r_[src[0][g], np.zeros(x.shape[1])], rcond=None
                )[0]
                scores.append(np.mean((z @ b - test[0][g]) ** 2))
            np.testing.assert_allclose(
                np.mean(scores), observed[label]["mse"][key], atol=6e-8, rtol=0
            )


def check_events(raw, observed):
    def design(v, x, paired):
        t, n = manual(v)

        def f(d):
            return np.c_[block(d), cols(d, POL).mean(1)]

        a = np.c_[x, f(t), cols(t, SHELTER).mean(1), f(n)]
        return np.c_[a, cols(n, SHELTER).mean(1)] if paired else a

    def loss(score, t, s):
        return np.mean(
            [
                logsumexp(score[t >= u]) - np.log(sum(t >= u)) - score[i]
                for i, u in enumerate(t)
                if s[i] and u <= 5 and sum(t >= u) > 1
            ]
        )

    for key in ["context", "paired"]:
        x, z = scale(*(design(*d[:2], key == "paired") for d in raw))

        def objective(w, x=x):
            return loss(x @ w, *raw[0][2:]) + 0.05 * (w @ w)

        res = minimize(
            objective, np.zeros(x.shape[1]), method="BFGS", options={"gtol": 1e-7}
        )
        if abs(res.jac).max() > 1e-6:
            raise ValueError("Numerical check failed")
        np.testing.assert_allclose(
            loss(z @ res.x, *raw[1][2:]), observed["loss"][key], atol=2e-6, rtol=0
        )


def check_internal(source, target, observed):
    from scipy.stats import rankdata

    def profile(data):
        def mid(k):
            r = rankdata(data[k])
            return (r - r.mean()) / (r.std() or 1)

        return {k: mid(k) for k in GENES + EXTRA + PARTNERS}

    src = profile(
        {k: v[:, 0] for k, v in source.items() if k in GENES + EXTRA + PARTNERS}
    )
    test = profile(target)
    for key in ["both", "strong", "partners", "shelterin", "core"]:
        errors = []
        for g, other in (POL, POL[::-1]):

            def predictors(d, key=key, other=other):
                groups = MODULES if key == "core" else MODULES[1:]
                x = np.column_stack([cols(d, grp).mean(1) for grp in groups])
                selected = [other]
                if key != "core":
                    selected += MODULES[0] + EXTRA
                if key in ("both", "partners"):
                    selected += PARTNERS
                if key in ("both", "shelterin"):
                    selected += SHELTER
                return np.c_[x, cols(d, selected)]

            a, b = scale(predictors(src), predictors(test))
            u = np.vstack([a, np.eye(a.shape[1]) * np.sqrt(len(a) / 10)])
            w = np.linalg.lstsq(u, np.r_[src[g], np.zeros(a.shape[1])], rcond=None)[0]
            errors.append(((b @ w - test[g]) ** 2).mean())
        np.testing.assert_allclose(
            np.mean(errors), observed["mse"][key], rtol=0, atol=6e-8
        )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    verify(folder)
    cohorts, data, records = load(folder)
    d = json.loads((HERE / "results.json").read_text())
    for i, k in enumerate(["Singapore", "TCGA"], 1):
        check_rna([data[0], data[i]], d[k])
    for j, k in enumerate(["survival", "recurrence"]):
        check_events(subjects(data, records, j), d[k])
    verify(folder, pins=PINS)
    rep = json.loads((HERE / "replication.json").read_text())
    for file, label in [(FP, "GSE124535"), (RC, "GSE144269")]:
        raw = matrix(folder, file)
        check_rna([data[0], np.stack([raw[k] for k in GENES], axis=2)], rep[label])
    verify(folder, pins=PIN)
    check_internal(
        cohorts[0],
        read(folder, NEW)[0],
        json.loads((HERE / "within.json").read_text())["GSE36376"],
    )
    print("Augmented least squares and independent event losses agree.")
