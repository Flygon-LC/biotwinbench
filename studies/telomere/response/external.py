"""Out-of-program transfer of the discovery and the leading post hoc alternative."""

from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_response import designs, percentile

from .cohort import modules, read

S3 = "Plasma cell surface signature (S3)"


def load(folder, external):
    d, r, age, prev, base, y, info, genes, names, panels, start, delta = read(
        folder, external
    )
    s = d.study
    m, c = modules(d, delta, panels)
    week = modules(d, delta + start, panels[:8])[0]
    idx = names.index(S3)
    x = designs(s, base, m[:, :8])
    x.update(
        {
            "minimal": base[:, [0, 2, 3]],
            "surface": np.c_[x["generic"], m[:, idx]],
            "together": np.c_[x["plasma"], m[:, idx]],
            "alone": np.c_[base, m[:, idx]],
            "week": np.c_[base, week[:, :6]],
            "week_generic": np.c_[base, week[:, :5]],
        }
    )
    return d, r, age, prev, y, info, x, m, c, idx, names, genes, panels, delta


def gains(loss):
    return {
        name: 100 * (1 - loss[a] / loss[b])
        for name, a, b in [
            ("s3", "surface", "generic"),
            ("both", "together", "plasma"),
            ("s3_clinical", "surface", "clinical"),
            ("s3_minimal", "surface", "minimal"),
            ("alone", "alone", "clinical"),
            ("link", "linked", "additive"),
            ("flex", "full", "flexible"),
            ("m156", "plasma", "generic"),
            ("week", "week", "clinical"),
            ("week_plasma", "week", "week_generic"),
        ]
        if a in loss and b in loss
    }


def aggregate(d, err, age=None):
    out = {}
    for k, idx in zip(d.names, d.keys, strict=True):
        if age is not None:
            idx = idx[age[idx]]
        if len(idx) > 0:
            loss = {model: float(np.mean(v[idx] ** 2)) for model, v in err.items()}
            out[k] = {"mse": loss, "gain": gains(loss)}
    for r in d.sites:
        ids = [key for key in d.names[d.region == r] if key in out]
        if ids:
            loss = {
                model: float(np.mean([out[k]["mse"][model] for k in ids]))
                for model in err
            }
            out[r] = {"mse": loss, "gain": gains(loss)}
    return out


def fixed_penalty(d, x, y):
    result = {}
    for p in [0.1, 1.0]:
        errors = {
            k: d.forecast(x[k], y, penalty_override=p)[0] - y
            for k in ["linked", "additive"]
        }
        report = aggregate(d, errors)
        result[str(p)] = {r: report[r]["gain"]["link"] for r in d.sites}
    return result


def intervals(d, x, y, t, z, a, err):
    rng = np.random.default_rng(411)
    models = [
        "generic",
        "surface",
        "plasma",
        "together",
        "clinical",
        "week",
        "week_generic",
        "linked",
        "additive",
    ]
    output = {}
    for label, n in [("fixed", 5000), ("retuned", 500)]:
        records = []
        for _ in range(n):
            w = d.resample(rng)
            if t is None:
                use = d
                test = w
                e = (
                    err
                    if label == "fixed"
                    else {k: d.forecast(x[k], y, w)[0] - y for k in models}
                )
            else:
                use = t
                test = t.resample(rng)
                e = (
                    err
                    if label == "fixed"
                    else {k: d.forecast(x[k], y, w, frozen=z[k])[0] - a for k in models}
                )
            losses = use.losses(np.column_stack([e[k] for k in models]), test)
            level = (
                use.average(losses)
                if t is None
                else losses[use.region == "IgG"].mean(0)
            )
            row = gains(dict(zip(models, level, strict=True)))
            records.append(list(row.values()))
        output[label] = dict(
            zip(
                row,
                np.quantile(records, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        )
    return output


def same_week(folder, t, a):
    rows = [line.split() for line in (Path(folder) / "early").read_text().splitlines()]
    out = {}
    for key, idx in zip(t.names, t.keys, strict=True):
        if key not in ("SDY1260", "SDY984"):
            continue
        data = np.array([z[7].split(",") for z in rows if z[0] == key], float)
        rank = np.column_stack([percentile(b) for b in data.T]).mean(1) - 0.5
        out[key] = float(np.mean((a[idx] - rank) ** 2))
    return out


def compare(folder, quick=False):
    d, _r, age, prev, y, _info, x, m, c, j, names, genes, panels, delta = load(
        folder, False
    )
    t, _q, _other_age, pre2, a, studies, z, v, h, l, labels, *_ = load(folder, True)
    if labels != names or j != l:
        raise ValueError("Unmatched panels")
    valid = (c.min(0) >= 2) & (h.min(0) >= 2)
    valid[:8] = False
    if not valid[j]:
        raise ValueError("No coverage")
    x["all"] = np.c_[x["clinical"], m[:, valid]]
    z["all"] = np.c_[z["clinical"], v[:, valid]]
    err = {key: d.forecast(b, y)[0] - y for key, b in x.items()}
    pred = {key: d.forecast(b, y, frozen=z[key]) for key, b in x.items()}
    ext = {key: value[0] - a for key, value in pred.items()}
    err.update(constant=-y, copy=prev - y)
    ext.update(constant=-a, copy=pre2 - a)
    out = {
        "region": aggregate(d, err),
        "heldout": aggregate(t, ext),
        "studies": studies,
        "sites": sorted(d.sites.tolist()),
        "same_week": same_week(folder, t, a),
        "fixed_link": fixed_penalty(d, x, y),
        "penalties": {key: value[1]["external"] for key, value in pred.items()},
        "coverage": c[:, j].tolist(),
        "new_coverage": h[:, j].tolist(),
        "all_panels": int(sum(valid)),
    }
    for key, who in [("older", age >= 60), ("younger", age < 60)]:
        by = aggregate(d, err, who)
        out[key] = {r: by[r]["gain"] for r in d.sites}
    if quick:
        return out
    out["resampling"] = intervals(d, x, y, t, z, a, ext)
    out["region_resampling"] = intervals(d, x, y, None, None, None, err)
    vals = {}
    for k in np.flatnonzero(valid):
        p = d.forecast(
            np.c_[x["generic"], m[:, k]], y, frozen=np.c_[z["generic"], v[:, k]]
        )[0]
        vals[names[k]] = float(
            100
            * (
                1
                - t.losses(p - a)[t.region == "IgG"].mean()
                / out["heldout"]["IgG"]["mse"]["generic"]
            )
        )
    out["module_gains"] = vals
    out["rank"] = 1 + sum(u >= vals[S3] - 1e-10 for k, u in vals.items() if k != S3)
    removed = {}
    for g in panels[j]:
        if not np.isfinite(delta[:, g]).any():
            continue
        sub = modules(d, delta, [panels[j][panels[j] != g]])[0]
        e = d.forecast(np.c_[x["generic"], sub], y)[0] - y
        removed[genes[g]] = float(
            100 * (1 - d.average(d.losses(e)) / d.average(d.losses(err["generic"])))
        )
    out["drop_gene"] = removed
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(compare(sys.argv[1]), indent=2, allow_nan=False))
