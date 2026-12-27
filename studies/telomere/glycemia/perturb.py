"""Frozen glycemia forecasts and a separate turnover test after donation."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_glycemia import turnover
from biotwinbench.simulators.telomere_metabolism import fit
from studies.telomere.tissues.sources import verify

from .evaluate import HERE, clean, test
from .sources import nhanes

PLAN = "98021f7592902f1452a93a9fb3491904b00ade1f7c63b712638214f7f765a1ea"
ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
FOOD = "pone.0138646.s005.xlsx"
FILES = {
    FOOD: (
        ROOT + "PMC4583280.1/" + FOOD,
        "792181d41219dd50a1d883b3150599ccdc9cffcd68db9b6fad34c61c93d6be60",
    ),
    "donation.xlsx": (
        ROOT + "PMC5261611.1/pone.0170802.s001.xlsx",
        "b01350ef21767627754bcdad729d71d74ca54b9d72e75236f0f7d8c518be4af1",
    ),
}
TIME = 7 * np.arange(1, 9)
CONTROLS = ["retain", "profile", "line", "base", "base2", "ridge", "ridge2"]
ASSIGN = ["slow", "fast", "reversed"]


def table(path):
    import openpyxl

    book = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        return list(book.worksheets[0].values)
    finally:
        book.close()


def meals(folder):
    header, *rows = table(folder / FOOD)
    names = ["HbA1c", "glycemie", "TG", "Chol", "HDL"]
    cols = [header.index(k) for k in names]
    persons = {}
    for r in rows:
        item = persons.setdefault(r[0], {})
        if r[1] in item:
            raise ValueError("Duplicate visit")
        item[r[1]] = np.array(
            [
                r[k] if isinstance(r[k], (int, float)) and r[k] > 0 else np.nan
                for k in cols
            ]
        )
    result = {}
    for key, days in [("M4", 120), ("M6", 180)]:
        cohort = []
        for visits in persons.values():
            h, g, t, c, l = visits["M0"]
            a, b = visits[key][:2]
            if not np.isfinite([h, g, t, c, l, a, b]).all():
                continue
            cohort.append(
                [
                    *np.log([h, g * 18.018, t * 100, c / l]),
                    days,
                    np.nan,
                    np.log(a),
                    np.log(b * 18.018),
                ]
            )
        result[key] = np.array(cohort)
    return result


def donors(folder):
    data = {}
    for r in table(folder / "donation.xlsx"):
        if not str(r[0]).startswith("Week "):
            continue
        day = int(r[0].split()[1])
        k, suffix = r[1].replace(",", ".").split(".")
        if int(suffix) != day and any(v is not None for v in r[2:12]):
            raise ValueError("Timing conflict")
        key = data.setdefault(k, {})
        if day in key:
            raise ValueError("Duplicate donor week")

        def average(pair):
            nums = [v for v in pair if v is not None]
            return sum(nums) / len(nums) if nums else np.nan

        key[day] = [average(r[c : c + 2]) for c in (2, 4, 6)] + [r[8], r[11]]
    groups = {}
    for code, name, n in [("Z", "Without", 23), ("A", "With", 21)]:
        a = np.array(
            [
                [values[k] for k in range(9)]
                for i, values in data.items()
                if i.startswith(code)
            ],
            float,
        )
        if a.shape != (n, 9, 5) or not np.isfinite(a[:, 0]).all() or np.nanmin(a) <= 0:
            raise ValueError("Unexpected panel")
        first = a[:, 0, :]
        signals = np.log(a[:, 1:, :4] / first[:, None, :4])
        observed = np.divide(
            np.nansum(signals[:, :, :3], 2),
            np.maximum(np.isfinite(signals[:, :, :3]).sum(2), 1),
        )
        observed[~np.isfinite(signals[:, :, :3]).any(2)] = np.nan
        features = np.c_[
            np.mean(np.log(first[:, :3]), 1), np.log(first[:, 4]), first[:, 3]
        ]
        groups[name] = features, observed, signals
    return groups


def curves(x, index):
    slow = np.exp(x[:, 1]) < 26.000001
    return {
        k: turnover(TIME, np.broadcast_to(r, (len(x),))[:, None])[index]
        for k, r in {
            "fixed": np.where(slow, 158, 78),
            "reversed": np.where(slow, 78, 158),
            "slow": 158,
            "fast": 78,
        }.items()
    }


def models(source, target, index=1):
    x, y = source
    n = len(target)
    pred = curves(target, index)
    pred["retain"] = np.zeros((n, 8))
    pred["profile"] = np.tile(np.nanmean(y, 0), (n, 1))
    for k, u in (
        ("line", np.tile(TIME, (len(x), 1))),
        ("scaled", curves(x, index)["fixed"]),
    ):
        a = np.nan_to_num(u * np.where(np.isfinite(y), 1.0, np.nan))
        slope = np.nansum(a * y) / (a * a).sum()
        pred[k] = slope * (np.tile(TIME, (n, 1)) if k == "line" else pred["fixed"])
    for name, cols in [("base", (0, 2)), ("ridge", (0, 1, 2))]:
        for quad in (True, False):
            est = []
            for j in range(8):
                ok = np.isfinite(y[:, j])
                model = fit(x[ok], y[ok, j], cols, quad)
                est.append(model.project(target)[:, 3])
            pred[name + ("2" if quad else "")] = np.stack(est, axis=1)
    return pred


def compare(y, pred):
    n = len(y)
    weights = np.random.default_rng(343).multinomial(n, np.full(n, 1 / n), 10000)
    err = {k: v - y for k, v in pred.items()}

    def scores(centered):
        loss = {
            k: np.nanmean((e - np.nanmean(e, 0) * centered) ** 2, 1)
            for k, e in err.items()
        }
        sums = {k: weights @ x for k, x in loss.items()}

        def gap(k, s):
            a, b = loss[k], loss[s]
            return {
                "gain": 100 * (1 - a.mean() / b.mean()),
                "range": np.quantile(
                    100 * (1 - sums[k] / sums[s]), [0.025, 0.975]
                ).tolist(),
                "deletion": 100 * (1 - ((a.sum() - a) / (b.sum() - b)).max()),
            }

        return {k: {s: gap(k, s) for s in loss if s != k} for k in ["fixed", "scaled"]}

    out = {
        "mse": {k: np.nanmean(e * e, 1).mean() for k, e in err.items()},
        "raw": scores(False),
        "centered": scores(True),
    }
    out["curves"] = {
        "observed": np.nanmean(y, 0).tolist(),
        **{
            k: np.nanmean(np.where(np.isfinite(y), v, np.nan), 0).tolist()
            for k, v in pred.items()
        },
    }
    out["counts"] = np.isfinite(y).sum(0).tolist()
    return out


def donation(groups):
    result = {}
    for name, other in [("With", "Without"), ("Without", "With")]:
        x, y, a = groups[other]
        q, t, b = groups[name]
        estimates = models((x, y), q)
        result[name] = {
            "n": len(t),
            "composite": compare(t, estimates),
            "hemoglobin": compare(b[:, :, 3], models((x, a[:, :, 3]), q, 0)),
        }
        for j, k in enumerate(["Premier", "Tosoh", "Roche"]):
            result[name][k] = compare(b[:, :, j], models((x, a[:, :, j]), q))
    decisions = {}
    for target in ["composite", "hemoglobin"]:
        tests = [r[target] for r in result.values()]
        decisions[target] = {
            k: all(
                v["gain"] >= 5 and min(v["range"][0], v["deletion"]) > 0
                for t in tests
                for name, v in t["raw"][k].items()
                if name in CONTROLS
            )
            for k in ("fixed", "scaled")
        }
        decisions[target]["timing"] = all(
            t[mode]["fixed"][k]["range"][0] > 0
            for t in tests
            for mode in ["raw", "centered"]
            for k in ASSIGN
        )
    return {"passes": decisions, "groups": result}


def study(folder, download):
    if sha256((HERE / "PERTURB.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    folder = verify(folder, download, FILES)
    train, _ = nhanes(folder, download)
    tests = meals(folder)
    food = {
        name: {k: test(train, x, j) for k, x in tests.items()}
        for j, name in enumerate(["A1C", "Glucose"])
    }
    old = json.loads((HERE / "results.json").read_text())
    return {
        "plan": PLAN,
        "food": food,
        "intervention_pass": {
            k: old[k]["Ukraine"]["pass"] and all(t["pass"] for t in v.values())
            for k, v in food.items()
        },
        "donation": donation(donors(folder)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(
            clean(study(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "perturb.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Perturbation results changed")
        print("Both perturbation tests reproduced.")
    else:
        path.write_text(text)
