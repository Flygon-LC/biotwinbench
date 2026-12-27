"""Row-based audit. Rebuild paths, fit controls directly, verify all 17 errors per panel."""

import json

import numpy as np

from .evaluate import HERE, main, tidy
from .sources import load


def complete(d):
    x, sex = d
    ok = np.isfinite(x[:, [0, 2, 3, 4, 5]]).all(1)
    t = x[ok, 0]
    design = np.column_stack(
        (np.ones(len(t)), sex[ok], t, np.maximum(0, t - 1), np.maximum(0, t - 18))
    )
    return design, x[ok][:, [2, 3, 5, 4]]


def independent(source, cal, test):
    X, S = source
    C, A = cal
    T, Y = test
    coeff = np.linalg.lstsq(X, S, rcond=None)[0]
    v = S - X @ coeff
    e = A - C @ coeff
    diff = e.mean(0)
    shift = (len(A) * diff + 4 * diff.mean()) / (len(A) + 4)
    scale = np.sqrt((len(e) * e.var(0) / v.var(0) + 12) / (len(e) + 12))
    cov = np.cov(v.T)
    cov = 0.95 * cov + 0.05 * np.diag(np.diag(cov))
    schemes = {}
    for tag in [
        "uncalibrated",
        "none",
        "all",
        "full",
        "MNBG",
        "MGBN",
        "MBNG",
        "GNBM",
        "GBNM",
        "GBMN",
        "BNMG",
        "BGNM",
        "BGMN",
        "ols",
        "olsBase",
        "pooled",
        "pooledBase",
    ]:
        error = []
        for j in range(4):
            omit = (
                "NMGB".index(tag[j])
                if tag.isupper()
                else (j ^ 1 if tag.endswith("Base") else -1)
            )
            i = [k for k in range(4) if k not in (j, omit)]
            if tag.startswith(("ols", "pooled")):
                tr = np.column_stack([X, S[:, i]])
                ca = np.column_stack([C, A[:, i]])
                te = np.column_stack([T, Y[:, i]])
                if tag.startswith("pooled"):
                    b = np.linalg.lstsq(
                        np.column_stack(
                            [
                                np.vstack([tr, ca]),
                                np.r_[np.zeros(len(tr)), np.ones(len(ca))],
                            ]
                        ),
                        np.r_[S[:, j], A[:, j]],
                        rcond=None,
                    )[0]
                    pred = te @ b[:-1] + b[-1]
                else:
                    b = np.linalg.lstsq(tr, S[:, j], rcond=None)[0]
                    pred = te @ b + (A[:, j] - ca @ b).mean()
            else:
                ratio = np.ones(4)
                if tag == "all":
                    ratio = scale
                elif tag not in ["uncalibrated", "none"]:
                    ratio[2] = scale[2]
                offset = T @ coeff + (0 if tag == "uncalibrated" else shift)
                b = np.linalg.solve(cov[np.ix_(i, i)], cov[i, j])
                pred = (
                    offset[:, j] + ((Y[:, i] - offset[:, i]) / ratio[i]) @ b * ratio[j]
                )
            error.append((Y[:, j] - pred) ** 2)
        schemes[tag] = np.column_stack(error)
    return schemes


def run(folder, download):
    scores = json.loads((HERE / "bridge.json").read_text())
    panels = load(folder, download)
    out = {}
    for name, d in panels.items():
        x = complete(panels["fresh" if name == "frozen" else "frozen"])
        z = complete(d)
        a = np.random.default_rng(149).permutation(len(z[0]))
        c, t = [tuple(v[i] for v in z) for i in [a[:24], a[24:]]]
        errs = independent(x, c, t)
        assert set(scores[name]["rmse"]) == set(errs)
        for key, error in errs.items():
            np.testing.assert_allclose(
                np.sqrt(error.mean()), scores[name]["rmse"][key], atol=6e-8, rtol=0
            )
        v = errs["full"]
        base = errs["uncalibrated"]
        out[name] = {
            "checked": len(errs),
            "byChannel": {
                k: np.sqrt(err.mean(0))
                for k, err in errs.items()
                if k in ("uncalibrated", "MNBG", "full", "pooled", "pooledBase")
            },
            "share": (base - v).mean(0) / (base - v).sum(1).mean(),
        }
        for key, sel in [("adult", t[0][:, 2] >= 18), ("under18", t[0][:, 2] < 18)]:
            out[name][key] = {
                "n": sel.sum(),
                "against": {
                    k: 100 * (1 - v[sel].mean() / errs[k][sel].mean())
                    for k in ("uncalibrated", "MNBG", "pooled", "pooledBase")
                },
            }
    return tidy(out)


if __name__ == "__main__":
    main(run, "audit.json")
