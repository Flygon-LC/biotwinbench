"""Check an average shift in measured HbA1c using ten public NHANES cycles."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .perturb import HERE, clean, turnover, verify

PLAN = "d115d0019f0a6347770eb63a74e21a85f086ba2f9e93df1d8ba38bf00f11b7b6"
INVENTORY = "e9782c4275c7a6e8b3532fb4f5fa547f7a07ee83fcccae379242345fad498f10"
MEASURES = {
    "A1C": "LBXGH",
    "Hb": "LBXHGB",
    "Glucose": "LBXSGL",
    "WBC": "LBXWBCSI",
    "RDW": "LBXRDW",
    "platelets": "LBXPLTSI",
    "TS": "TELOMEAN",
}


def inventory():
    lines = (HERE / "survey_sources.txt").read_bytes()
    if sha256(lines).hexdigest() != INVENTORY:
        raise ValueError("Source list changed")
    groups = {}
    for line in lines.decode().splitlines():
        k, d, url = line.split()
        groups.setdefault(int(url.split("/")[-3]), {})[k + ".xpt"] = (url, d)
    return groups


def sample(folder, download=False):
    import pandas as pd

    groups = []
    design = []
    fields = set(MEASURES.values()) | {
        "HSQ580",
        "RIDAGEYR",
        "RIAGENDR",
        "BMXBMI",
        "DIQ010",
        "SDMVSTRA",
        "SDMVPSU",
    }
    for year, files in sorted(inventory().items()):
        path = verify(folder, download, files)
        parts = []
        for f in files:
            tab = pd.read_sas(path / f, format="xport").set_index("SEQN")
            if not tab.index.is_unique:
                raise ValueError("Duplicate study key")
            cols = sorted(fields.intersection(tab.columns))
            if not cols:
                raise ValueError(f"Unrecognized source {f}")
            parts.append(tab[cols])
            if "SDMVSTRA" in cols:
                design.append(tab[["SDMVSTRA", "SDMVPSU"]].dropna().drop_duplicates())
        a = pd.concat(parts, axis=1, verify_integrity=True)
        ok = (
            a.HSQ580.between(1, 12)
            & a.RIDAGEYR.between(20, 79)
            & (a.DIQ010 == 2)
            & a.RIAGENDR.isin([1, 2])
        )
        ok &= (a[sorted(fields - {"TELOMEAN"})] > 0).all(axis=1) & (a.LBXGH > 2.152)
        a = a[ok].copy()
        a["year"] = year
        a["LBXGH"] = (a.LBXGH - 2.152) / 0.09148
        groups.append(a.reset_index(drop=True))
    tab = pd.concat(groups, ignore_index=True)
    ds = pd.concat(design, ignore_index=True)
    if ds.duplicated().any():
        raise ValueError("Overlapping strata")
    return {k: v.to_numpy() for k, v in tab.items()}, ds.to_numpy()


def resample(a, ds, draws, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros((draws, len(a["year"])), dtype=np.int8)
    for i in sorted(set(a["SDMVSTRA"])):
        j = a["SDMVSTRA"] == i
        units = sorted(ds[ds[:, 0] == i, 1])
        probs = rng.multinomial(
            len(units), np.full(len(units), 1 / len(units)), size=draws
        )
        w[:, j] = probs[:, np.searchsorted(units, a["SDMVPSU"][j])]
    return w


def variables(a, endpoint="A1C", mode="linear"):
    x = [a["RIDAGEYR"], a["RIAGENDR"] - 1, np.log(a["BMXBMI"])]
    if endpoint != "Glucose":
        x.append(np.log(a["LBXSGL"]))
    if mode == "blood":
        x.extend([np.log(a["LBXHGB"]), np.log(a["LBXRDW"])])
    return np.column_stack(x), np.log(a[MEASURES[endpoint]])


def errors(a, endpoint="A1C", mode="linear", w=None):
    x, y = variables(a, endpoint, mode)
    if w is None:
        w = np.ones(len(x))
    train = (a["HSQ580"] >= 4) & (w > 0)
    weight = w[train].astype(float)
    shared = np.eye(len(np.unique(a["year"])))[
        np.unique(a["year"], return_inverse=True)[1]
    ]
    if min(shared[train].sum(0)) == 0:
        raise ValueError("No reference for cycle")

    def standard(z):
        z = z - np.average(z[train], 0, weights=weight)
        return z / np.maximum(
            np.sqrt(np.average(z[train] ** 2, 0, weights=weight)), 1e-9
        )

    x = standard(x)
    if mode == "quadratic":
        i, j = np.triu_indices(x.shape[1])
        keep = (i != 1) | (j != 1)
        x = np.c_[x, standard(x[:, i[keep]] * x[:, j[keep]])]
    z = np.c_[shared, x]
    p = z[train]
    penalty = np.diag([0] * shared.shape[1] + [0.01] * x.shape[1])
    coef = np.linalg.solve(
        p.T @ (weight[:, None] * p) + weight.sum() * penalty, p.T @ (weight * y[train])
    )
    return y - z @ coef


def shift(days, index=1):
    return turnover(days, np.array([78, 158]), removed=0.1)[index].mean()


def ranges(v):
    return [v[0], *np.quantile(v[1:], [0.025, 0.975])]


def summarize(e, w, correction, other=0.0):
    weights = w.astype(float)
    totals = weights.sum(1)
    weights = weights[totals > 0] / totals[totals > 0, None]
    return {
        "n": len(e),
        "residual": ranges(weights @ e),
        "gain": ranges(
            100 * (1 - (weights @ (e - correction) ** 2) / (weights @ (e - other) ** 2))
        ),
    }


def subset(a, idx):
    return {k: v[idx] for k, v in a.items()}


def primary(a, ds, other):
    m = a["HSQ580"]
    recent = m == 1
    w = resample(a, ds, 10000, 345)
    weights = np.vstack([np.ones(len(m)), w])
    result = {
        "n": len(m),
        "reference": int((m >= 4).sum()),
        "models": {},
        "sensitivity": {},
        "specificity": {},
    }
    for mode in ("linear", "quadratic", "blood"):
        e = errors(a, mode=mode)
        free = errors(other, mode=mode)[other["HSQ580"] == 1].mean()
        outcome = summarize(e[recent], weights[:, recent], shift(28))
        outcome["versus_empirical"] = summarize(
            e[recent], weights[:, recent], shift(28), free
        )["gain"]
        outcome["empirical"] = free
        result["models"][mode] = outcome
        if mode == "blood":
            continue
        sens = {}
        for name, idx, day in [
            ("men", recent & (a["RIAGENDR"] == 1), 28),
            ("women", recent & (a["RIAGENDR"] == 2), 28),
            ("month2", m == 2, 56),
            ("month3", m == 3, 84),
            ("day14", recent, 14),
            ("day42", recent, 42),
        ]:
            sens[name] = summarize(e[idx], weights[:, idx], shift(day))
        sens["omit"] = {}
        for yr in np.unique(a["year"]):
            b = subset(a, a["year"] != yr)
            err = errors(b, mode=mode)[b["HSQ580"] == 1]
            sens["omit"][str(yr)] = 100 * (
                1 - ((err - shift(28)) ** 2).mean() / (err**2).mean()
            )
        refits = []
        for v in resample(a, ds, 1000, 346):
            if v[recent].sum() == 0:
                continue
            try:
                r = errors(a, mode=mode, w=v)[recent]
            except ValueError:
                continue
            avg = np.average(
                np.c_[r, r**2, (r - shift(28)) ** 2], axis=0, weights=v[recent]
            )
            refits.append([avg[0], 100 * (1 - avg[2] / avg[1])])
        lo, hi = np.quantile(refits, [0.025, 0.975], axis=0)
        sens["refit"] = {
            "draws": len(refits),
            "residual": [lo[0], hi[0]],
            "gain": [lo[1], hi[1]],
        }
        result["sensitivity"][mode] = sens
        outcome["pass"] = (
            outcome["gain"][0] >= 5
            and min(
                outcome["gain"][1],
                sens["men"]["gain"][0],
                sens["women"]["gain"][0],
                *sens["omit"].values(),
            )
            > 0
            and hi[0] < 0
        )
    for var in ["Hb", "Glucose", "WBC", "platelets", "RDW", "TS"]:
        idx = np.isfinite(a[MEASURES[var]]) & (a[MEASURES[var]] > 0)
        if not idx.any():
            continue
        b = subset(a, idx)
        e = errors(b, endpoint=var)[b["HSQ580"] == 1]
        out = summarize(e, weights[:, idx & recent], shift(28, 0))
        if var != "Hb":
            del out["gain"]
        result["specificity"][var] = out
    return result


def run(folder, download):
    if sha256((HERE / "SURVEY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    a, ds = sample(folder, download)
    eras = [subset(a, a["year"] < 2009), subset(a, a["year"] >= 2009)]
    results = {
        name: primary(eras[j], ds, eras[1 - j])
        for j, name in enumerate(["early", "late"])
    }
    models = [g["models"][k] for g in results.values() for k in ["linear", "quadratic"]]
    ok = all(v["pass"] for v in models)
    return {
        "plan": PLAN,
        "correction": shift(28),
        "Hb": shift(28, 0),
        "gain_pass": ok,
        "superior": ok and all(v["versus_empirical"][1] > 0 for v in models),
        "eras": results,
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
    path = HERE / "survey.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Survey result changed")
        print("Survey results match.")
    else:
        path.write_text(text)
