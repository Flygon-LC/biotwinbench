"""Predict UK association patterns with whole disease categories left out."""

import argparse
import ast
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_incidence import SEX_SPECIFIC, block_fit
from studies.telomere.populations.evaluate import clean

from .extension import SOLID
from .sources import SITES, panels, ratio, us

HERE = Path(__file__).parent
PLAN = "a91ed25cb9650784e672ce333fda31a4b2a7d56df93da87fe1ea1274123dd169"


def matches(folder, download, *, codes_only=False):
    from openpyxl import load_workbook

    plan = (HERE / "ORGANS.md").read_bytes()
    if sha256(plan).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    codes = ast.literal_eval(plan.decode().split("CODES=")[1].splitlines()[0])
    data = panels(folder, download, SOLID)
    groups = {k: "Cancer" for k in [*SITES, *SOLID]}
    sex = set(SEX_SPECIFIC)
    with closing(
        load_workbook(folder / "4_ESM.xlsx", read_only=True, data_only=True)
    ) as book:
        rows = list(book["Supplementary Table 11"].values)
        which = {rows[j][2]: c for j, c in codes.items()}
        if codes_only:
            return which
        if len(which) != len(codes):
            raise ValueError("Duplicate labels")
        for j in codes:
            group, site = rows[j][1:3]
            groups[site] = group
            if j in (58, 61, 64, 65, 67):
                sex.add(site)
        for row in book["Supplementary Table 12"].values:
            site = str(row[3]).replace("’", "'").replace("Ménière", "Meniere")
            if site not in which:
                continue
            record = next(r for r in rows if r[2] == site)
            for name, i, col in [("UK", 8, 5), ("MR", 4, 4)]:
                cases, den = map(int, row[i].split("/"))
                if site in data[name] or not 100 <= cases < den or cases != record[col]:
                    raise ValueError(site)
                data[name][site] = (*ratio(row[i + 1]), cases)
    with closing(
        load_workbook(folder / "5_ESM.xlsx", read_only=True, data_only=True)
    ) as book:
        cols = us(list(book["ST4.PheWAS"].values)[3:], which, cancer=False)
        for k, v in cols.items():
            data[k].update(v)
    if any(data[k][site][2] < 100 for site in which for k in ("US", "EUR", "UK", "MR")):
        raise ValueError("Case minimum")
    return groups, sex, data


def arrays(raw, s="US", t="UK", omit=None, cancer=False):
    groups, sex, data = raw
    keys = [k for k, g in groups.items() if g != omit and (cancer or g != "Cancer")]
    labels = np.array([groups[k] for k in keys])

    def column(k, j=0):
        return np.array([data[k][name][j] for name in keys])

    x, y = column(s), column(t)
    nuisance = np.column_stack(
        (np.log(column(s, 2)), np.log(column(t, 2)), [k in sex for k in keys])
    )
    uncertainty = np.log(np.column_stack((column(s, 1), column(t, 1))))
    return (
        keys,
        labels,
        x,
        y,
        nuisance,
        uncertainty,
        column("MR" if s in ("UK", "MR") else "PGS"),
    )


def matrix(groups):
    weights = (np.unique(groups)[:, None] == groups).astype(float)
    return weights / weights.sum(1)[:, None]


def gain(a, b):
    return 100 * (1 - a / b)


def score(raw, s="US", t="UK", penalty=0.1, omit=None, cancer=False, details=False):
    names, labels, x, y, c, u, g = arrays(raw, s, t, omit, cancer)
    test = labels == "Cancer" if cancer else np.ones(len(y), bool)
    w = matrix(labels[test])

    def fit(z):
        p, b = block_fit(
            z[None], y[None], labels, penalty, "Cancer" if cancer else None
        )
        return p[0], b[0]

    fits = {"zero": (np.zeros(test.sum()), None)}
    for key, z in [
        ("mean", np.zeros_like(x[:, None])),
        ("source", x[:, None]),
        ("base", c),
        ("full", np.c_[c, x]),
        ("se", np.c_[c, u]),
        ("se_full", np.c_[c, u, x]),
    ]:
        fits[key] = fit(z)
    contrasts = {
        "mean": ("source", "mean"),
        "zero": ("source", "zero"),
        "adjusted": ("full", "base"),
        "se": ("se_full", "se"),
    }
    if s not in ("MR", "PGS"):
        fits["genetic"] = fit(np.c_[c, g])
        fits["plus"] = fit(np.c_[c, g, x])
        contrasts["extra"] = ("plus", "genetic")
    err = {k: p - y[test] for k, (p, _) in fits.items()}
    loss = {k: w @ v**2 for k, v in err.items()}

    def compare(m):
        return {k: gain(m[a], m[b]) for k, (a, b) in contrasts.items()}

    res = compare({k: v.mean() for k, v in loss.items()})
    if not details:
        return res
    centered = {k: np.mean(v - (w @ err[k]) ** 2) for k, v in loss.items()}
    rng = np.random.default_rng(812)
    wt = rng.multinomial(len(w), np.full(len(w), 1 / len(w)), 10000)
    return {
        "gain": res,
        "centered": compare(centered),
        "equal_disease": compare({k: (v**2).mean() for k, v in err.items()}),
        "minimum_slope": min(fits["source"][1].min(), fits["full"][1].min()),
        "by_group": {
            k: dict(
                n=int((labels == k).sum()),
                **compare({j: v[i] for j, v in loss.items()}),
            )
            for i, k in enumerate(np.unique(labels[test]))
        },
        "ranges": {
            k: np.quantile(v, [0.025, 0.975]).tolist()
            for k, v in compare({k: wt @ v for k, v in loss.items()}).items()
        }
        if not cancer
        else {},
        "predictions": {
            names[i]: dict(
                group=labels[i],
                source_effect=x[i],
                observed=y[i],
                **{k: v[0][j] for k, v in fits.items()},
            )
            for j, i in enumerate(np.flatnonzero(test))
        },
    }


def specificity(raw, observed):
    _, labels, x, y, c, u, _ = arrays(raw)
    w = matrix(labels)
    rng = np.random.default_rng(812)

    def batch(a, b):
        control = np.broadcast_to(c, (*b.shape, c.shape[-1]))

        def loss(z):
            p, _ = block_fit(z, b, labels)
            return ((p - b) ** 2 @ w.T).mean(1)

        return gain(loss(np.concatenate((control, a[..., None]), -1)), loss(control))

    tails = []
    perturb = []
    for j in range(10):
        a = np.tile(x, (1000 - int(j == 9), 1))
        for group in np.unique(labels):
            mask = labels == group
            a[:, mask] = rng.permuted(a[:, mask], axis=1)
        tails.extend(batch(a, np.broadcast_to(y, a.shape)))
        b = rng.normal(size=(1000, len(y), 2)) * np.exp(u)
        perturb.extend(batch(x + b[:, :, 0], y + b[:, :, 1]))
    return {
        "permutation_tail": (1 + int(np.sum(np.array(tails) >= observed - 1e-10)))
        / 10000,
        "perturb_range": np.quantile(perturb, [0.025, 0.975]).tolist(),
    }


def run(folder, download=False):
    raw = matches(folder, download)
    main = score(raw, details=True)
    diagnostic = specificity(raw, main["gain"]["adjusted"])
    delete = {k: score(raw, omit=k) for k in main["by_group"]}
    scale = [score(raw, penalty=p) for p in (0.01, 1)]
    passed = bool(
        min(
            main["minimum_slope"],
            main["gain"]["se"],
            main["gain"]["extra"],
            main["centered"]["adjusted"],
        )
        > 0
        and diagnostic["permutation_tail"] < 0.025
        and all(
            main["gain"][k] > 5
            and main["ranges"][k][0] > 0
            and min(v[k] for v in [*delete.values(), *scale]) > 0
            for k in ("adjusted", "mean")
        )
    )
    return {
        "plan": PLAN,
        "main": main,
        "pass": passed,
        "specificity": diagnostic,
        "omit": delete,
        "penalties": scale,
        "other": {
            s + " to " + t: score(raw, s, t, details=True)
            for s, t in [
                ("UK", "US"),
                ("MR", "US"),
                ("PGS", "UK"),
                ("residual", "UK"),
                ("EUR", "UK"),
                ("PGS", "MR"),
            ]
        },
        "cancer": score(raw, cancer=True, details=True),
    }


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
    path = HERE / "organs.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Other disease results changed")
        print("Whole disease category exclusions reproduced.")
    else:
        path.write_text(text)
