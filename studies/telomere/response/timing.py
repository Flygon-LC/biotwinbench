"""Explore measurement timing in the same held-out people."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from biotwinbench.simulators.telomere_response import (
    Studies,
    center,
    designs,
    percentile,
)

from .cohort import modules, read
from .external import load


def matched(folder, genes):
    rows = [k.split() for k in (Path(folder) / "timing").read_text().splitlines()]
    f = np.fromfile(Path(folder) / "levels", dtype="<f8").reshape(-1, len(genes))
    batches = {}
    offset = 0
    for name, a, sex, ab in rows:
        n = 2 if name == "SDY67" else 4
        batches.setdefault(name, []).append(
            (
                float(a),
                float(sex),
                np.array(ab.split(","), float),
                f[offset : offset + n],
            )
        )
        offset += n
    if offset != len(f):
        raise ValueError("Invalid expression block")
    return batches


def prepare(groups):
    age, sex, titers, values = map(np.asarray, zip(*groups, strict=True))
    pre, same, y = np.split(
        np.column_stack([percentile(c) for c in titers.T]), 3, axis=1
    )
    base = pre.mean(1)
    concurrent = same.mean(1)
    s = np.zeros(len(y))
    baseline = center(s, np.c_[age, age**2, sex, base, pre.min(1), pre.max(1), base**2])
    hard = center(s, np.c_[age, pre, same, base, base**2, concurrent, concurrent**2])
    return baseline, hard, values, y.mean(1) - 0.5, base - 0.5, concurrent - 0.5


def surface(folder):
    d, _, _, _, y, _, x, m, c, j, _names, *_ = load(folder, False)
    t, _, _, _, a, _, z, v, h, *_ = load(folder, True)
    valid = (c.min(0) >= 2) & (h.min(0) >= 2)
    valid[:8] = False
    valid[5] = True

    def mse(model, other, p):
        e = d.forecast(model, y, penalty_override=p)[0] - y
        f = d.forecast(model, y, frozen=other, penalty_override=p)[0] - a
        return np.array([d.average(d.losses(e)), t.losses(f)[t.region == "IgG"].mean()])

    out = {}
    for p in [None, 0.1, 1.0]:
        ref = mse(x["generic"], z["generic"], p)
        g = 100 * (
            1
            - np.array(
                [
                    mse(np.c_[x["generic"], m[:, k]], np.c_[z["generic"], v[:, k]], p)
                    for k in np.flatnonzero(valid)
                ]
            )
            / ref
        )
        score = g[np.flatnonzero(valid) == j][0]
        out[str(p)] = {
            "n": len(g),
            "gain": score.tolist(),
            "rank": (1 + (g > score + 1e-9).sum(0)).tolist(),
        }
    return out


def score(folder, quick=False):
    d, _, _, _, base, y, _, genes, names, panels, start, delta = read(folder)
    levels = start + delta
    m, c = modules(d, levels, panels)
    source = designs(d.study, base, m[:, :8])
    diff = designs(d.study, base, modules(d, delta, panels[:8])[0])
    full = matched(folder, genes)
    keys = ["clinical", "generic", "plasma", "additive", "linked"]
    out = {"batches": {}}
    visits = {}
    hard = {}
    for name, data in full.items():
        b, now, v, u, prior, ab = prepare(data)
        n = len(u)
        one = SimpleNamespace(keys=[np.arange(n)])
        s = np.zeros(n)
        days = [0, 3] if name == "SDY67" else [0, 1, 3, 14]

        def predict(raw, models, one=one, s=s, b=b, u=u):
            vals = modules(one, raw, panels[:8])[0]
            test = designs(s, b, vals)
            return {k: d.forecast(models[k], y, frozen=test[k])[0] - u for k in keys}

        errors = {}
        for idx, day in enumerate(days):
            for k, e in predict(v[:, idx], source).items():
                errors[f"d{day}_{k}"] = e
            if idx:
                for k, e in predict(v[:, idx] - v[:, 0], diff).items():
                    errors[f"change{day}_{k}"] = e
        errors.update(concurrent=ab - u, baseline=prior - u, constant=-u)
        out["batches"][name] = {
            "n": n,
            "mse": {k: float(np.mean(e**2)) for k, e in errors.items()},
        }
        if name == "SDY67":
            continue
        visit = v[:, -1]
        fea = modules(one, visit, panels[:8])[0]
        hard[name] = {
            "base": now,
            "plasma": np.c_[now, fea[:, 5]],
            "six": np.c_[now, fea[:, :6]],
            "all": np.c_[now, fea, center(s, fea[:, 6] * fea[:, 7])],
        }
        visits[name] = (b, u, visit, prior, ab)
    groups = np.concatenate(
        [np.repeat(i, len(g[1])) for i, g in enumerate(visits.values())]
    )
    b, u, visit, prior, ab = [
        np.concatenate([g[i] for g in visits.values()]) for i in range(5)
    ]
    keys2 = [np.flatnonzero(groups == i) for i in range(2)]
    target = SimpleNamespace(keys=keys2)
    tm, tc = modules(target, visit, panels)
    test = designs(groups, b, tm[:, :8])

    def losses(err):
        return np.mean([np.mean(err[idx] ** 2, axis=0) for idx in keys2], axis=0)

    def forecast(k, p=None, w=None):
        return d.forecast(source[k], y, w, frozen=test[k], penalty_override=p)[0] - u

    def change(model, baseline):
        return float(100 * (1 - losses(model) / losses(baseline)))

    out["fixed_penalty"] = {
        str(p): change(forecast("plasma", p), forecast("generic", p))
        for p in [0.1, 1.0]
    }

    # Split by arm for external tests. Within an arm, five inner groups tune ridge.
    def follow(w=None):
        predictions = {k: [] for k in next(iter(hard.values()))}
        for train, hold in [(1, 0), (0, 1)]:
            i = keys2[train]
            inner = np.arange(len(i)) % 5
            sub = Studies(inner, inner)
            for k, values in predictions.items():
                z = list(hard.values())
                preds = sub.forecast(
                    z[train][k], u[i], None if w is None else w[i], frozen=z[hold][k]
                )[0]
                values.extend(preds)
        return {k: np.array(a) - u for k, a in predictions.items()}

    cmp = follow()
    out["antibody"] = {
        name: {k: float(np.mean(v[i] ** 2)) for k, v in cmp.items()}
        for i, name in zip(keys2, visits, strict=True)
    }
    if quick:
        return out
    rng = np.random.default_rng(413)
    main = forecast("plasma")
    generic = forecast("generic")
    alt = {}
    for j in np.flatnonzero((c.min(0) >= 2) & (tc.min(0) >= 2)):
        if j < 8:
            continue
        errors = (
            d.forecast(
                np.c_[source["generic"], m[:, j]],
                y,
                frozen=np.c_[test["generic"], tm[:, j]],
            )[0]
            - u
        )
        alt[names[j]] = change(errors, generic)
    out["placement"] = {
        "n": len(alt) + 1,
        "rank": 1 + sum(v >= change(main, generic) - 1e-9 for v in alt.values()),
    }
    blocks = [i[(prior[i] >= 0) == side] for i in keys2 for side in [True, False]]
    extra = (
        main
        + u
        - d.forecast(
            source["plasma"], y, frozen=np.c_[test["generic"], np.zeros(len(u))]
        )[0]
    )
    cnt = 0
    for _ in range(499):
        idx = np.arange(len(u))
        for block in blocks:
            idx[block] = rng.permutation(block)
        cnt += int(losses(main - extra + extra[idx]) <= losses(main) + 1e-12)
    out["shuffled"] = (1 + cnt) / 500
    out["deleted"] = {}
    for j in panels[5]:
        if not np.isfinite(levels[:, j]).any():
            continue
        remove = [panels[5][panels[5] != j]]
        z = modules(d, levels, remove)[0]
        z2 = modules(target, visit, remove)[0]
        e = (
            d.forecast(
                np.c_[source["generic"], z], y, frozen=np.c_[test["generic"], z2]
            )[0]
            - u
        )
        out["deleted"][genes[j]] = change(e, generic)
    pairs = {
        "over_baseline": ("plasma", "clinical"),
        "over_generic": ("plasma", "generic"),
        "over_concurrent": ("plasma", "concurrent"),
        "local_single": ("local_plasma", "local_base"),
        "local_six": ("local_six", "local_base"),
        "local_all": ("local_all", "local_base"),
        "link": ("linked", "additive"),
    }

    def models(w, tw):
        return {
            **{k: forecast(k, w=w) for k in keys},
            **{"local_" + k: v for k, v in follow(tw).items()},
            "concurrent": ab - u,
        }

    saved = models(None, None)
    out["gain"] = {key: change(saved[a], saved[b]) for key, (a, b) in pairs.items()}
    for mode, nrep in [("fixed", 5000), ("retuned", 500)]:
        gains = []
        for _ in range(nrep):
            tw = np.concatenate(
                [rng.multinomial(len(i), np.ones(len(i)) / len(i)) for i in keys2]
            )
            if mode == "retuned":
                saved = models(d.resample(rng), tw)
            values = losses(
                np.column_stack(list(saved.values())) * np.sqrt(tw[:, None])
            )
            score = dict(zip(saved, values, strict=True))
            gains.append([100 * (1 - score[a] / score[b]) for a, b in pairs.values()])
        out[mode] = dict(
            zip(
                pairs,
                np.quantile(gains, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        )
    out["surface"] = surface(folder)
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(score(sys.argv[1]), indent=2, allow_nan=False))
