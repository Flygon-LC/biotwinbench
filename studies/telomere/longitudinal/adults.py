"""Evaluate baseline information in a two-assay study and a geographic holdout."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_followup import PENALTIES, ChangeModel, partition
from studies.telomere.tissues.sources import verify

from .evaluate import HERE, clean

FILES = {
    "creles.dta": (
        "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0223766.s001",
        "6ba6737bce46c956fd59162cf298018e9f6ff9c3181a6f0ce74869d7ca911575",
    ),
    "twin.csv": (
        "https://zenodo.org/records/3929510/files/empirical%20data.csv",
        "1c645d89ee6b4cb4a62b97d3c94656c62bc3f3371723ee8bc1b4a40cf697ba19",
    ),
}


def paired(ref, new):
    if ref.shape != new.shape or not np.isfinite([ref, new]).all():
        raise ValueError("incomplete scores")
    n = len(ref)
    # Reuse the same resamples across models of a given cohort size.
    w = bootstrap(n)
    gains = 100 * (1 - (w @ new) / (w @ ref))
    values = 100 * (1 - new.mean(0) / ref.mean(0))
    return {
        "gain": float(np.mean(values)),
        "ci": np.quantile(gains.mean(axis=1), [0.025, 0.975]).tolist(),
        "component": values.tolist(),
        "component_ci": np.quantile(gains, [0.025, 0.975], axis=0).T.tolist(),
        "rmse_before": np.sqrt(ref.mean(0)).tolist(),
        "rmse_after": np.sqrt(new.mean(0)).tolist(),
    }


@lru_cache(maxsize=3)
def bootstrap(n):
    return (
        np.random.default_rng(27182)
        .multinomial(n, np.full(n, 1 / n), size=5000)
        .astype(float)
    )


def assay(path):
    records = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            person = records[row["Person"]]
            if row["Time"] in person:
                raise ValueError("duplicate")
            person[row["Time"]] = [float(row[k]) for k in ("qPCR", "TRF.Mean")]
    x, y = (np.log(np.asarray([v[t] for v in records.values()])) for t in ("1", "2"))
    out = {}
    for j, name in enumerate(("qpcr", "southern")):
        err = defaultdict(list)
        for i in range(len(x)):
            train = np.arange(len(x)) != i
            a = x[train]
            z = y[train, j]
            err["repeat"].append((x[i, j] - y[i, j]) ** 2)
            err["mean"].append((x[i, j] + np.mean(z - a[:, j]) - y[i, j]) ** 2)
            for k, cols in (("own", [j]), ("proxy", [1 - j]), ("both", [0, 1])):
                fit = np.column_stack([np.ones(len(a)), a[:, cols]])
                b = np.linalg.lstsq(fit, z, rcond=None)[0]
                err[k].append((b[0] + x[i, cols] @ b[1:] - y[i, j]) ** 2)
                if k == "both":
                    alt = np.repeat(x[i : i + 1], len(a), axis=0)
                    alt[:, 1 - j] = a[:, 1 - j]
                    err["swapped"].append(np.mean((b[0] + alt @ b[1:] - y[i, j]) ** 2))
        score = paired(np.array(err["own"])[:, None], np.array(err["both"])[:, None])
        score["wins"] = int(np.sum(np.array(err["both"]) < err["own"]))
        score["rmse"] = {key: float(np.sqrt(np.mean(v))) for key, v in err.items()}
        out[name] = score
    return {"n": len(x), **out}


TARGETS = ["ts_num", "disctot", "detcogniesc"]
PHYSICAL = ["disctot", "detcogniesc", "gripaju", "bmi"]
BLOOD = ["crsadj", "hbsaju", "pcraju", "tgsaju", "tothdlratio", "dheas"]
TECH = ["yrdna", "inpilot", "bloodfresh"]
BASE = ["age", "age2", "male", "sin", "cos", "yrinterv", "dproxy"]
OPTIONAL = ["gripaju", "bmi", *BLOOD]
LINKS = {
    "body_to_ts": (["ts_num"], "own", "blood"),
    "blood_to_ts": (["ts_num"], "physical", "blood"),
    "function": (PHYSICAL[:2], "own", "physical"),
    "grip": (PHYSICAL[:2], "no_grip", "physical"),
    "blood": (PHYSICAL[:2], "physical", "blood"),
    "ts_to_function": (PHYSICAL[:2], "technical", "with_ts"),
}


def frame(path):
    import pandas as pd

    fields = [
        "idsujeto",
        "wave",
        "age",
        "exage",
        "eduyear",
        "male",
        "mointerv",
        "yrinterv",
        "dproxy",
        "nicoya",
        *TECH,
        "ts_num",
        *PHYSICAL,
        *BLOOD,
    ]
    table = pd.read_stata(path, convert_categoricals=False, columns=fields)
    a, b = (table[table.wave == j].set_index("idsujeto").sort_index() for j in [1, 2])
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("duplicate wave")
    idx = a.dropna(subset=TARGETS).index.intersection(b.dropna(subset=TARGETS).index)
    a, b = a.loc[idx].copy(), b.loc[idx].copy()
    if not (
        (a.male == b.male) & (a.exage < b.exage) & (a.ts_num > 0) & (b.ts_num > 0)
    ).all():
        raise ValueError("invalid visit alignment")
    a = a.astype(float)
    a["age2"] = (a.age - 75) ** 2
    a["cos"] = np.cos(np.pi * a.mointerv / 6)
    a["sin"] = np.sin(np.pi * a.mointerv / 6)
    a["gripaju"] -= 10.8 * (1 - a.male)
    for col in BLOOD:
        a[col] = np.log(a[col])
    a["ts_num"] = np.log(a.ts_num)
    b["ts_num"] = np.log(b.ts_num.astype(float))
    return a, b[TARGETS] - a[TARGETS]


def columns(target, name):
    core = BASE + ([*TECH, "ts_num"] if target == "ts_num" else [])
    if name == "own":
        return core + ([] if target == "ts_num" else [target])
    if name == "no_grip":
        return core + [k for k in PHYSICAL if k != "gripaju"]
    if name == "physical":
        return core + PHYSICAL
    if name == "blood":
        return core + PHYSICAL + BLOOD
    if name == "technical":
        return core + PHYSICAL + BLOOD + TECH
    if name == "with_ts":
        return core + PHYSICAL + BLOOD + TECH + ["ts_num"]
    raise ValueError(name)


def transform(x, med, optional):
    return np.column_stack([np.where(np.isnan(x), med, x), np.isnan(x[:, optional])])


def tuned(x, y, inner, optional, nonlinear):
    loss = np.zeros(len(PENALTIES))
    for f in range(5):
        train = inner != f
        med = np.nanmedian(x[train], axis=0)
        model = ChangeModel.path(
            transform(x[train], med, optional), y[train], nonlinear
        )
        pred = model.predict(transform(x[~train], med, optional))
        loss += np.sum((pred - y[~train, None]) ** 2, axis=0)
    med = np.nanmedian(x, axis=0)
    model = ChangeModel.path(transform(x, med, optional), y, nonlinear)
    model.coef = model.coef[:, loss.argmin()]
    return model, med


def swaps(x, sex, age, selected, model, med, optional, y):
    result = np.full(len(x), np.nan)
    strata = sex * 100 + age // 10
    for g in np.unique(strata):
        members = np.flatnonzero(strata == g)
        if len(members) < 2:
            continue
        # Fixed number of random alternative matches for large strata.
        rng = np.random.default_rng(5715)
        left = np.repeat(members, 40)
        right = members[
            (
                np.repeat(np.arange(len(members)), 40)
                + rng.integers(1, len(members), len(left))
            )
            % len(members)
        ]
        z = x[left].copy()
        z[:, selected] = x[right][:, selected]
        pred = model.predict(transform(z, med, optional))
        result[members] = ((pred - y[left]) ** 2).reshape(-1, 40).mean(axis=1)
    return result


def study(a, b, nonlinear):
    folds = np.full(len(a), -1)
    region = a.nicoya.to_numpy() == 1
    folds[~region] = partition(a.index[~region], "creles-outer/")
    errors = {}
    swapped = {}
    for target in TARGETS:
        y = b[target].to_numpy()
        names = {
            v
            for targets, ref, new in LINKS.values()
            if target in targets
            for v in [ref, new]
        }
        for name in sorted(names):
            cols = columns(target, name)
            optional = [i for i, k in enumerate(cols) if k in OPTIONAL]
            x = a[cols].to_numpy()
            err = errors[target, name] = np.full(len(y), np.nan)
            for f in range(-1, 5):
                train = (folds >= 0) & (folds != f)
                test = folds == f
                inner = partition(a.index[train], "creles-inner/")
                model, med = tuned(x[train], y[train], inner, optional, nonlinear)
                err[test] = (
                    model.predict(transform(x[test], med, optional)) - y[test]
                ) ** 2
                for key, (targets, ref, new) in LINKS.items():
                    if new != name or target not in targets:
                        continue
                    selected = [
                        i for i, k in enumerate(cols) if k not in columns(target, ref)
                    ]
                    z = swapped.setdefault((key, target), np.full(len(y), np.nan))
                    z[test] = swaps(
                        x[test],
                        a.male.to_numpy()[test],
                        a.age.to_numpy()[test],
                        selected,
                        model,
                        med,
                        optional,
                        y[test],
                    )
    report = {}
    for key, (targets, ref, new) in LINKS.items():
        scores = {}
        for group, keep in (("development", ~region), ("nicoya", region)):
            r, v = (
                np.column_stack([errors[t, k][keep] for t in targets])
                for k in (ref, new)
            )
            s = paired(r, v)
            sex = a.male.to_numpy()[keep]
            s["by_sex"] = [
                float(100 * np.mean(1 - v[sex == j].mean(0) / r[sex == j].mean(0)))
                for j in (0, 1)
            ]
            bad = np.column_stack([swapped[key, t][keep] for t in targets])
            valid = np.isfinite(bad).all(axis=1)
            s["swap_n"] = int(valid.sum())
            s["gain_over_swap"] = float(
                100 * np.mean(1 - v[valid].mean(0) / bad[valid].mean(0))
            )
            scores[group] = s
        report[key] = scores
    return report


def run(folder, download):
    folder = verify(folder, download, FILES)
    a, b = frame(folder / "creles.dta")
    first = study(a, b, False)
    second = study(a, b, True)
    return clean(
        {
            "plan": hashlib.sha256((HERE / "ADULTS.md").read_bytes()).hexdigest(),
            "assay": assay(folder / "twin.csv"),
            "development": int((a.nicoya == 0).sum()),
            "nicoya": int((a.nicoya == 1).sum()),
            "linear": first,
            "quadratic": second,
            "passed": {
                k: all(
                    first[k][g]["gain"] >= 2
                    and first[k][g]["ci"][0] > 0
                    and second[k][g]["gain"] > 0
                    for g in ("development", "nicoya")
                )
                for k in LINKS
            },
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    r = run(args.directory, args.download)
    if args.check:
        if r != json.loads((HERE / "adults.json").read_text()):
            raise SystemExit("archive mismatch")
        print("Adult study and method comparison replay match.")
    else:
        print(json.dumps(r, indent=2, allow_nan=False))
