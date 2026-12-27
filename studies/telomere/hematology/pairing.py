"""Balanced removal of one companion per outcome, with all four readings scored."""

from hashlib import sha256
from itertools import permutations

import numpy as np
from sklearn.model_selection import KFold

from biotwinbench.simulators.telomere_hematology import conditional

from .evaluate import HERE, bootstrap, ci, gain, main, tidy
from .link import design, gram
from .sources import load

NAMES = "NMGB"
PAIRS = [
    "".join(NAMES[i] for i in p)
    for p in permutations(range(4))
    if all(i != j for i, j in enumerate(p))
]
FOCAL = "MNBG"


def rules(m, shrink):
    # Put each pair first once and restore columns to canonical order.
    out = np.zeros((*m.shape[:-2], 9, 4, 5))
    for j in (0, 2):
        order = [0, 1, 2, 3] if j == 0 else [2, 3, 0, 1]
        ix = [0, 1, 2, 3, 4, *[5 + i for i in order]]
        v = m[..., ix, :][..., ix]
        coef = {}
        for rem in (0, 2, 3, 4):
            fit = conditional(v, 5, [k for k in [0, 2, 3] if k != rem], shrink)
            coef[rem] = fit[..., np.argsort(ix), :]
        for k in (0, 1):
            for b in range(5):
                if j + k == b:
                    continue
                reduced = 4 if b == 4 else 0 if b < j + 2 and b >= j else order.index(b)
                out[..., j + k, b] = coef[reduced][..., k]
    return out


def aggregate(loss):
    return {
        tag: np.stack([loss[..., i, NAMES.index(k)] for i, k in enumerate(tag)], -1)
        for tag in PAIRS
    } | {"full": loss[..., 4]}


def summarize(central, draws):
    orig = aggregate(central)
    boot = aggregate(draws)

    def block(idx):
        def gains(d):
            val = {k: t[..., idx].mean(-1) for k, t in d.items()}
            return {k: gain(val["full"], v) for k, v in val.items() if k != "full"}

        z, b = gains(orig), gains(boot)
        rivals = [k for k in z if any(k[i] != FOCAL[i] for i in idx)]
        gap = b[FOCAL] - np.max([b[k] for k in rivals], axis=0)
        return {
            "advantage": [z[FOCAL] - max(z[k] for k in rivals), *ci(gap)],
            "effects": {k: [v, *ci(b[k])] for k, v in z.items()},
        }

    return {"joint": block([0, 1, 2, 3]), "T": block([0, 1])}


def evaluate(train, test):
    rng = np.random.default_rng(237)
    X, Y = design(train, 4), design(test, 4)
    a = bootstrap(rng, X, 2000)
    b = bootstrap(rng, Y, 2000)
    out = {}
    for name, shrink in (("sim", 0.05), ("ols", 0)):
        c = rules(X.T @ X, shrink)
        p = rules(gram(X, a), shrink)
        loss = np.einsum("ij,jkl->ikl", Y, c) ** 2
        for tag, i in (("all", np.ones(len(Y), bool)), ("after", Y[:, 2] >= 1)):
            m = gram(Y, b * i)
            boot = np.einsum("nijk,nil,nljk->njk", p, m, p, optimize=True)
            out[name + tag] = summarize(loss[i].mean(0), boot)
    scores = np.zeros((len(Y), 4, 5))
    for i, j in KFold(5, shuffle=True, random_state=149).split(Y):
        c = rules(Y[i].T @ Y[i], 0.05)
        scores[j] = np.einsum("ij,jkl->ikl", Y[j], c) ** 2
    out["local"] = summarize(scores.mean(0), np.einsum("ni,ijk->njk", b, scores))
    residuals = Y[:, 5:] - Y[:, :5] @ np.linalg.lstsq(Y[:, :5], Y[:, 5:], rcond=None)[0]
    out["correlation"] = [
        {"n": i.sum(), "r": np.corrcoef(residuals[i].T)}
        for i in (Y[:, 2] < 1, (Y[:, 2] >= 1) & (Y[:, 3] < 17), Y[:, 3] == 17)
    ]
    return out


def run(folder, download):
    z = load(folder, download)
    return tidy(
        {
            "plan": sha256((HERE / "PAIRING.md").read_bytes()).hexdigest(),
            "fresh": evaluate(z["frozen"], z["fresh"]),
            "frozen": evaluate(z["fresh"], z["frozen"]),
        }
    )


if __name__ == "__main__":
    main(run, "pairing.json")
