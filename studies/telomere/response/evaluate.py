"""Frozen comparisons. All scores concern relative antibody assays."""

import itertools

import numpy as np

from biotwinbench.simulators.telomere_response import Studies, center, designs

from .cohort import modules, read

PAIRS = {
    "plasma": ("plasma", "generic"),
    "link": ("linked", "additive"),
    "flex": ("full", "flexible"),
    "telo": ("additive", "plasma"),
    "simple": ("simple", "clinical"),
    "immune": ("plasma", "clinical"),
}


def gains(scores):
    return {k: float(100 * (1 - scores[a] / scores[b])) for k, (a, b) in PAIRS.items()}


def summary(d, errors):
    e = d.losses(np.column_stack(list(errors.values())))

    def row(values):
        mse = dict(zip(errors, values.tolist(), strict=True))
        return {"mse": mse, "gain": gains(mse)}

    return {
        "overall": row(d.average(e)),
        "region": {r: row(e[d.region == r].mean(0)) for r in d.sites},
        "study": {s: row(v) for s, v in zip(d.names, e, strict=True)},
    }


def fit(d, x, y, copy):
    predictions = {k: d.forecast(z, y) for k, z in x.items()}
    err = {
        "constant": -y,
        "copy": copy - y,
        **{k: v[0] - y for k, v in predictions.items()},
    }
    return err, {k: v[1] for k, v in predictions.items()}


def run(folder, quick=False):
    d, r, age, prev, base, y, info, genes, names, panels, start, delta = read(folder)
    mods, counts = modules(d, delta, panels)
    if counts[:, :8].min() < 2:
        raise ValueError("Incomplete panels")
    s = d.study
    x = designs(s, base, mods[:, :8])
    err, pens = fit(d, x, y, prev)
    res = summary(d, err)
    res.update(
        n=len(y),
        studies=info,
        counts=counts[:, :8].tolist(),
        older=int(sum(age >= 60)),
        penalties=pens,
    )
    for name, mask in [("younger", age < 60), ("older_test", age >= 60)]:
        res[name] = summary(
            Studies(s[mask], r[mask]), {k: v[mask] for k, v in err.items() if k in x}
        )["overall"]
    for key, data in [
        ("baseline", start),
        ("shared", delta),
        ("week", delta + start),
        ("change", delta),
    ]:
        m, n = modules(d, data, panels[:8], key == "shared")
        if n.min() < 1:
            raise ValueError("Missing module")
        a = designs(s, base, m)
        errs, _ = fit(
            d,
            a,
            y - prev if key == "change" else y,
            prev * 0 if key == "change" else prev,
        )
        res[key] = summary(d, errs)["overall"]
        if key == "shared":
            res["shared_counts"] = n[0].tolist()
    res["deletion"] = {}
    for name in [*d.names, "whole_blood"]:
        keep = ~np.isin(s, ["SDY520", "SDY640"] if name == "whole_blood" else [name])
        sub = Studies(s[keep], r[keep])
        e, _ = fit(sub, {k: v[keep] for k, v in x.items()}, y[keep], prev[keep])
        res["deletion"][name] = summary(sub, e)["overall"]["gain"]
    if quick:
        return res
    res["resampling"] = uncertainty(d, x, y, err)
    res["specificity"] = specificity(d, x, y, age, prev, mods, counts, names, err)
    removed = {}
    for j in panels[5]:
        if not np.isfinite(delta[:, j]).any():
            continue
        tmp, _ = modules(d, delta, [panels[5][panels[5] != j]])
        z = np.c_[x["generic"], tmp]
        changed = d.forecast(z, y)[0] - y
        removed[genes[j]] = float(
            100
            * (1 - d.average(d.losses(changed)) / d.average(d.losses(err["generic"])))
        )
    res["drop_gene"] = removed
    return res


def uncertainty(d, x, y, errors):
    rng = np.random.default_rng(410)
    out = {}
    for key, N in [("fixed", 5000), ("retune", 500)]:
        rows = []
        for i in range(N):
            w = d.resample(rng)
            e = np.column_stack(
                [
                    (d.forecast(z, y, w)[0] - y if key == "retune" else errors[k])
                    for k, z in x.items()
                ]
            )
            loss = d.losses(e, w)
            rows.append(
                [
                    list(gains(dict(zip(x, level, strict=True))).values())
                    for level in [
                        d.average(loss),
                        *[loss[d.region == r].mean(0) for r in d.sites],
                    ]
                ]
            )
        bounds = np.quantile(rows, [0.025, 0.975], axis=0)
        out[key] = {
            r: {k: bounds[:, i, j].tolist() for j, k in enumerate(PAIRS)}
            for i, r in enumerate(["overall", *d.sites])
        }
    return out


def specificity(d, x, y, age, prev, mods, counts, names, errors):
    rng = np.random.default_rng(410)
    groups = [idx[(age[idx] >= 60) == a] for idx in d.keys for a in (True, False)]
    blocks = [idx[(prev[idx] >= 0) == b] for idx in groups for b in (True, False)]

    def mse(z):
        return d.average(d.losses(z))

    def gain(base, add):
        return float(
            100
            * (1 - mse(d.forecast(np.c_[x[base], add], y)[0] - y) / mse(errors[base]))
        )

    out = {}
    for name, base, k in [("plasma", "generic", 5), ("link", "additive", 7)]:
        if name == "plasma":

            def extra(index):
                return mods[index, 5]

            alt = {
                names[j]: gain(base, mods[:, j])
                for j in range(8, len(names))
                if counts[:, j].min() >= 2
            }
        else:

            def extra(index):
                return center(d.study, mods[:, 6] * mods[index, 7])

            alt = {
                names[i] + " x " + names[j]: gain(
                    base, center(d.study, mods[:, i] * mods[:, j])
                )
                for i, j in itertools.combinations(range(8), 2)
                if (i, j) != (6, 7)
            }
        original = gain(base, extra(np.arange(len(y))))
        shuffled = []
        for i in range(499):
            index = np.arange(len(y))
            for idx in blocks:
                index[idx] = rng.permutation(idx)
            shuffled.append(gain(base, extra(index)))
        out[name] = {
            "gain": original,
            "shuffle_tail": (1 + sum(t >= original - 1e-10 for t in shuffled)) / 500,
            "range": np.quantile(shuffled, [0.025, 0.975]).tolist(),
            "rank": 1 + sum(t >= original - 1e-10 for t in alt.values()),
            "alternatives": alt,
        }
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(run(sys.argv[1]), indent=2, allow_nan=False))
