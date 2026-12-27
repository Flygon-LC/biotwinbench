"""Does a link add information after accounting for two other cell populations?"""

from collections import defaultdict
from hashlib import sha256

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures

from biotwinbench.simulators.telomere_hematology import clock, conditional

from .evaluate import HERE, bootstrap, ci, gain, main, tidy
from .sources import colonies, load


def design(data, k, adult=True):
    z, s = data
    x = np.column_stack([clock(z[:, 0], s, adult), z[:, [2, 3, 5, 4, 6][:k]]])
    return x[np.isfinite(x).all(1)]


def gram(x, w):
    flat = (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    return (w @ flat).reshape((*w.shape[:-1], x.shape[1], x.shape[1]))


def fits(m, k):
    size = m.shape[-1] - k
    full = [0, *range(2, k)]
    selections = {
        "full": full,
        "age": [],
        "background": full[1:],
        "sibling": [0],
        "G": [2],
        "B": [3],
        "siblingG": [0, 2],
        "siblingB": [0, 3],
    }
    v = {name: conditional(m, size, i) for name, i in selections.items()}
    v["shared"] = conditional(m, size, full, common=True)
    for name, i in [("ols", full), ("olsBase", full[1:])]:
        v[name] = conditional(m, size, i, shrink=0)
    return v


def polynomial(x, y, linked, j):
    cols = [1, 2, 3, 4, *([6 - j] if linked else []), *range(7, x.shape[1])]
    # Scale age pieces before taking products. Training moments standardize each product.
    scale = np.array([1, 1, 17, 82] + [10] * (len(cols) - 4))
    p = PolynomialFeatures(2)
    return [p.fit_transform(d[:, cols] / scale) for d in (x, y)]


def ridge(m, h):
    c = m[..., :-1, :-1].copy()
    i = np.arange(1, c.shape[-1])
    var = np.maximum(c[..., i, i] - c[..., i, 0] ** 2 / c[..., 0, 0, None], 1e-10)
    c[..., i, i] += h * var
    return np.linalg.solve(c, m[..., :-1, -1:])[..., 0]


def tune(X, y):
    m = np.column_stack([X, y])

    def risk(h):
        return np.mean(
            [
                np.mean((X[j] @ ridge(m[i].T @ m[i], h) - y[j]) ** 2)
                for i, j in KFold(5, shuffle=True, random_state=149).split(X)
            ]
        )

    return min([0.001, 0.01, 0.1, 1], key=risk)


def gap(data, adult):
    x = design(data, 4, adult)
    return np.linalg.lstsq(x[:, :-4], x[:, -4] - x[:, -3], rcond=None)[0]


def outside(sets, external, minimum):
    fits = {k: [gap(d, k == "full") for d in sets.values()] for k in ("full", "early")}
    mean = np.mean(
        [np.mean(design(d, 4)[:, 5] - design(d, 4)[:, 6]) for d in sets.values()]
    )
    err = defaultdict(list)
    for (donor, _, age), g in external.items():
        if min(len(g[k]) for k in ["Naive T", "Memory T"]) < minimum:
            continue
        delta = np.median(g["Naive T"]) - np.median(g["Memory T"])
        pred = [
            clock(np.array([age]), np.array([0.5]), tag == "full")[0]
            @ np.mean(fits[tag], axis=0)
            for tag in ("full", "early")
        ]
        err[donor].append((np.array([*pred, mean, 0]) - delta) ** 2)
    v = np.stack([np.mean(i, axis=0) for i in err.values()])
    return {
        "donors": len(err),
        "groups": sum(map(len, err.values())),
        "rmse": dict(
            zip(["full", "early", "mean", "zero"], np.sqrt(v.mean(0)), strict=True)
        ),
    }


def loss(x, w):
    obs = (x @ w) ** 2
    return obs.mean(-1)


def compare(train, test, k):
    rng = np.random.default_rng(441)
    x, y = design(train, k), design(test, k)
    a, b = bootstrap(rng, x, 2000), bootstrap(rng, y, 2000)
    refits = fits(gram(x, a), k)
    base = fits(x.T @ x, k)
    err = {key: loss(y, v) for key, v in base.items()}
    details = {key: ((y @ v) ** 2).mean(0) for key, v in base.items()}
    u, v = design(train, k, False), design(test, k, False)
    refits["early"] = conditional(gram(u, a), 4, [0, *range(2, k)])
    err["early"] = loss(v, conditional(u.T @ u, 4, [0, *range(2, k)]))
    mask = y[:, 2] >= 1
    weights = {"all": b, "after": b * mask}
    blocks = {tag: {} for tag in weights}
    for tag, w in weights.items():
        for key, c in refits.items():
            z = v if key == "early" else y
            blocks[tag][key] = np.einsum("nij,nij->n", c, gram(z, w) @ c) * 0.5
    settings = {}
    for linked in [True, False]:
        tree = "trees" if linked else "treesBase"
        reg = "ridge" if linked else "ridgeBase"
        err[reg] = np.zeros(len(y))
        err[tree] = np.zeros(len(y))
        settings[reg] = []
        for block in blocks.values():
            block[reg] = np.zeros(len(b))
        for j in (0, 1):
            X, Y = polynomial(x, y, linked, j)
            h = tune(X, x[:, 5 + j])
            settings[reg].append(h)
            aug = np.column_stack([X, x[:, 5 + j]])
            err[reg] += 0.5 * (Y @ ridge(aug.T @ aug, h) - y[:, 5 + j]) ** 2
            cols = [1, 2, 3, 4, *([6 - j] if linked else []), *range(7, x.shape[1])]
            model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=12,
                random_state=149,
            )
            err[tree] += (
                0.5
                * (model.fit(x[:, cols], x[:, 5 + j]).predict(y[:, cols]) - y[:, 5 + j])
                ** 2
            )
            for i in range(0, len(a), 100):
                span = slice(i, i + 100)
                coeff = ridge(gram(aug, a[span]), h)
                e = (coeff @ Y.T - y[:, 5 + j]) ** 2
                for tag, w in weights.items():
                    blocks[tag][reg][span] += 0.5 * (w[span] * e).sum(-1)
        for tag, w in weights.items():
            blocks[tag][tree] = w @ err[tree]
    summary = {}
    for tag, draws in blocks.items():
        active = mask if tag == "after" else np.ones(len(mask), bool)
        summary[tag] = {}
        for key, e in err.items():
            fk = key.startswith("tree")
            left = weights[tag] @ err["full"] if fk else draws["full"]
            summary[tag][key] = {
                "rmse": np.sqrt(e[active].mean()),
                "gain": gain(err["full"][active].mean(), e[active].mean()),
                "fixed" if fk else "refit": ci(gain(left, draws[key])),
            }
    order = np.tile(np.arange(len(y)), (999, 1))
    for i in [y[:, 2] < 1, (y[:, 2] >= 1) & (y[:, 4] == 0), y[:, 4] > 0]:
        order[:, i] = rng.permuted(order[:, i], axis=1)
    # Replace each sibling's residual around its background prediction.
    unlinked = y @ base["background"]
    e = y @ base["full"]
    w = base["full"][[6, 5], [0, 1]]
    shuffled = e + (unlinked[order][:, :, ::-1] - unlinked[:, ::-1]) * w
    shuffled = (shuffled**2).mean(axis=(1, 2))
    return {
        "n": len(y),
        "training": len(x),
        "after": mask.sum(),
        "summary": summary,
        "directions": details,
        "settings": settings,
        "beaten": (shuffled > err["full"].mean()).sum(),
    }


def run(folder, download):
    sets = load(folder, download)
    other = colonies(folder, download)
    out = {
        "plan": sha256((HERE / "LINK.md").read_bytes()).hexdigest(),
        "external": outside(sets, other, 1),
        "three": outside(sets, other, 3),
    }
    for name, test in sets.items():
        train = sets["frozen" if name == "fresh" else "fresh"]
        out[name] = {
            "primary": compare(train, test, 4),
            "plus": compare(train, test, 5),
        }
    return tidy(out)


if __name__ == "__main__":
    main(run, "link.json")
