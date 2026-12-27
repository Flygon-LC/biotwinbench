"""Post-scoring controls. Recompute scaling and both fits on resampled categories."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_incidence import PENALTIES
from studies.telomere.populations.evaluate import clean

from . import hospitals, organs

HERE = Path(__file__).parent


def moments(x, y, g):
    design = np.column_stack((np.ones(len(y)), x, y))
    return np.array([design[g == k].T @ design[g == k] for k in np.unique(g)])


def losses(m, weights, penalty):
    """Cross-validated MSE per held-out category from resampled raw second moments."""
    w = np.atleast_2d(weights)
    if (w < 0).any() or ((w > 0).sum(1) < 2).any():
        raise ValueError("Need two or more groups")
    out = []
    for j, test in enumerate(m):
        train = w.copy()
        train[:, j] = 0
        total = np.einsum("ik,kab->iab", train, m)
        means = total[:, 0, 1:] / total[:, 0, :1]
        cov = (
            total[:, 1:, 1:] / total[:, 0, :1, None]
            - means[:, :, None] * means[:, None, :]
        )
        a = cov[:, :-1, :-1].copy()
        idx = np.arange(a.shape[1])
        a[:, idx, idx] += penalty * np.where(
            a[:, idx, idx] > 1.0e-14, a[:, idx, idx], 1.0
        )
        beta = np.linalg.solve(a, cov[:, :-1, -1:])[..., 0]
        slopes = np.column_stack((beta, -np.ones(len(beta))))
        err = np.column_stack((-(means * slopes).sum(1), slopes))
        out.append(np.einsum("ij,jk,ik->i", err, test, err) / test[0, 0])
    return np.array(out).T


def nested(m):
    w = np.ones(len(m))
    all_err = np.array([losses(m, w, p)[0] for p in PENALTIES])
    chosen = []
    for j in range(len(m)):
        subset = np.delete(m, j, 0)
        dev = [losses(subset, np.ones(len(subset)), p).mean() for p in PENALTIES]
        chosen.append(int(np.argmin(dev)))
    return all_err[chosen, np.arange(len(m))], [PENALTIES[i] for i in chosen]


def check(x, y, g, z):
    m0, m1 = moments(z, y, g), moments(np.c_[z, x], y, g)
    n = len(m0)
    w = np.ones(n)
    e0, e1 = (losses(m, w, 0.1)[0] for m in (m0, m1))
    wt = np.random.default_rng(477).multinomial(n, w / n, 5000)
    wt = wt[(wt > 0).sum(1) >= 2]
    a, b = ((losses(m, wt, 0.1) * wt).sum(1) for m in (m0, m1))
    base, k0 = nested(m0)
    full, k1 = nested(m1)
    return {
        "size": len(y),
        "groups": n,
        "main": organs.gain(e1.mean(), e0.mean()),
        "refit_interval": np.quantile(organs.gain(b, a), [0.025, 0.975]).tolist(),
        "draws": len(a),
        "nested": organs.gain(full.mean(), base.mean()),
        "penalties": [k0, k1],
        "leave_two_min": min(
            organs.gain(e1[keep].mean(), e0[keep].mean())
            for i in range(n)
            for j in range(i)
            for keep in [~np.isin(np.arange(n), [i, j])]
        ),
    }


def run(folder, download=False):
    r = hospitals.read(folder, download)
    raw = organs.matches(folder, download)
    names, g, x, y, z, u, p = organs.arrays(raw)
    result = {"UK": check(x, y, g, z)}
    codes = organs.matches(folder, False, codes_only=True)
    if list(codes) != names:
        raise ValueError("Unexpected site order")
    idx = np.array([k in r for k in codes.values()])
    hospital = np.array([r[k][1:3] for k in codes.values() if k in r])
    result["UK with hospitals"] = check(
        x[idx], y[idx], g[idx], np.c_[z[idx], hospital, p[idx]]
    )
    # Compare the entire measured US block against genetics, ascertainment and proliferation.
    flags = np.array([r[k][-2:] for k in codes.values() if k in r])
    mr = np.array([raw[2]["MR"][k][0] for k in names])[idx]
    measured = np.c_[x[idx], hospital]
    controls = np.c_[z[idx], u[idx], flags, p[idx]]
    result["UK US block"] = check(measured, y[idx], g[idx], controls)
    result["UK US block and MR"] = check(measured, y[idx], g[idx], np.c_[controls, mr])
    result["UK US block without destination metadata"] = check(
        measured, y[idx], g[idx], np.c_[z[idx, 0], z[idx, 2], flags, p[idx]]
    )
    result["UK each source"] = [check(v, y[idx], g[idx], controls) for v in measured.T]
    eligible = ~flags.any(1)
    result["UK excluding proliferative"] = check(
        x[idx][eligible], y[idx][eligible], g[idx][eligible], controls[eligible]
    )
    result["UK with proliferation flags"] = check(
        x[idx], y[idx], g[idx], np.c_[z[idx], flags]
    )
    result["UK with genetics"] = check(x[idx], y[idx], g[idx], np.c_[z[idx], p[idx]])
    a = organs.score(raw, details=True)["predictions"]

    def test_drop(removed):
        subset = ({k: v for k, v in raw[0].items() if k not in removed}, *raw[1:])
        return organs.score(subset)["adjusted"]

    result["omit_one"] = {key: test_drop([key]) for key in names}
    top = sorted(
        names,
        key=lambda k: (
            (a[k]["base"] - a[k]["observed"]) ** 2
            - (a[k]["full"] - a[k]["observed"]) ** 2
        ),
        reverse=True,
    )[:5]
    result["largest_five"] = [top, test_drop(top)]
    for i, key in enumerate(("Marshfield", "Vanderbilt")):
        main = {k: v for k, v in r.items() if v[5] >= 100}
        group = np.array([v[0] for v in main.values()])
        d = np.array([v[1:] for v in main.values()])
        z = np.c_[d[:, 5:], d[:, 1 - i]]
        result[key] = check(d[:, 2], d[:, i], group, z)
        result[key + " with score"] = check(d[:, 2], d[:, i], group, np.c_[z, d[:, 3]])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "stress.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Stress results changed")
        print("Independent moment-based refits reproduced.")
    else:
        path.write_text(text)
