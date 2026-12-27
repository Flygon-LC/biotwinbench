"""Check transfer between two clinical biobanks using an additional US study."""

import argparse
import ast
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_incidence import block_fit, permuted_predictions
from studies.telomere.populations.evaluate import ROOT, clean, verify

from .extension import SOLID
from .organs import PLAN as ORGAN_PLAN
from .organs import gain, matrix
from .sources import FILES, PHECODES, SITES

HERE = Path(__file__).parent
PLAN = "286e9f7840a9a97def2fbb7f43db604205665f2abd3cee41a0842b226661ee02"
INPUTS = {
    "third.xlsx": (
        ROOT + "PMC10199259.1/mmc2.xlsx",
        "b4b6f30ce6af3508533558d40dfdda992feebd9e97b3d18a8ff193a792b7677a",
    ),
    "5_ESM.xlsx": FILES["5_ESM.xlsx"],
}


def read(folder, download=False):
    from openpyxl import load_workbook

    folder = verify(folder, download, INPUTS)
    with closing(
        load_workbook(folder / "5_ESM.xlsx", read_only=True, data_only=True)
    ) as a:
        us = {r[0]: r for r in list(a["ST4.PheWAS"].values)[3:]}
    with closing(
        load_workbook(folder / "third.xlsx", read_only=True, data_only=True)
    ) as a:
        sheet = a.worksheets[8]
        if (
            not sheet.title.startswith("ST7.")
            or sheet["J3"].value != "PMRP"
            or sheet["P3"].value != "BioVU"
        ):
            raise ValueError("Wrong biobanks")
        lines = list(sheet.values)[4:]
    out = {}
    for r in lines:
        code = r[1]
        if code not in us:
            continue
        u = us[code]
        if (
            r[2].lower() != u[2].lower()
            or r[3].lower() != u[1].lower()
            or u[8] == "<21"
        ):
            continue
        n = np.array([r[9], r[15], int(u[8].replace(",", ""))])
        se = np.array([r[12], r[18], float(u[6])])
        if (
            min(se) <= 0
            or min(n) <= 0
            or code in out
            or u[4] not in ("Hematologic", "Non-Hematologic", "-")
        ):
            raise ValueError("Invalid row")
        out[code] = (
            r[3],
            r[11],
            r[17],
            float(u[5]),
            float(u[43]) if u[43] not in ("-", "NA", "<21") else np.nan,
            min(n),
            *np.log(n),
            *np.log(se),
            float(u[4] == "Hematologic"),
            float(u[4] == "Non-Hematologic"),
        )
    return out


def evaluate(rows, dest, penalty=0.1, hold=None, detail=False):
    group = np.array([r[0] for r in rows.values()])
    data = np.array([r[1:] for r in rows.values()])
    y = data[:, dest]
    other = data[:, 1 - dest]
    x = data[:, 2]
    pgs = data[:, 3]
    z = data[:, 5:]
    base = np.c_[z, other]
    if not np.isfinite(np.c_[y, x, base]).all():
        raise ValueError("Nonfinite value")

    def fit(a):
        return block_fit(a[None], y[None], group, penalty, hold)[0][0]

    index = group == hold if hold else np.ones(len(y), bool)
    w = matrix(group[index])
    pred = {
        "primary": fit(base),
        "plus": fit(np.c_[base, x]),
        "metadata": fit(z),
        "other": fit(other[:, None]),
        "mean": fit(z[:, :1] * 0),
        "zero": 0.0,
        "direct": x[index],
    }
    if np.isfinite(pgs).all():
        pred["score"] = fit(np.c_[base, pgs])
    errors = {k: p - y[index] for k, p in pred.items()}
    mse = {k: w @ v**2 for k, v in errors.items()}

    def compare(a):
        return {
            k: gain(a["direct" if k == "zero" else "plus"], v)
            for k, v in a.items()
            if k not in ("plus", "direct")
        }

    answer = compare({k: v.mean() for k, v in mse.items()})
    if not detail:
        return answer
    rng = np.random.default_rng(911)
    counts = rng.multinomial(len(w), np.full(len(w), 1 / len(w)), 10000)
    distribution = compare({k: counts @ v for k, v in mse.items()})
    n = 0
    for i in range(10):
        draw = np.tile(x, (1000 - int(i == 9), 1))
        for name in np.unique(group):
            mask = group == name
            draw[:, mask] = rng.permuted(draw[:, mask], axis=1)
        e = permuted_predictions(base, y, group, draw) - y
        n += int(np.sum((e**2 @ w.T).mean(1) <= mse["plus"].mean() + 1e-14))
    return {
        "n": len(rows),
        "gain": answer,
        "mse": {k: v.mean() for k, v in mse.items()},
        "centered": compare(
            {k: np.mean(mse[k] - (w @ v) ** 2) for k, v in errors.items()}
        ),
        "permutation_tail": (1 + n) / 10000,
        "ranges": {
            k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in distribution.items()
        },
        "categories": {
            name: {
                "n": int((group == name).sum()),
                "base": mse["primary"][j],
                "full": mse["plus"][j],
                "gain": gain(mse["plus"][j], mse["primary"][j]),
            }
            for j, name in enumerate(np.unique(group))
        },
    }


def run(folder, download=False):
    plan = (HERE / "ORGANS.md").read_bytes()
    if (
        sha256(plan).hexdigest() != ORGAN_PLAN
        or sha256((HERE / "HOSPITALS.md").read_bytes()).hexdigest() != PLAN
    ):
        raise ValueError("Plan changed")
    prior = (
        set(ast.literal_eval(plan.decode().split("CODES=")[1].splitlines()[0]).values())
        | set(SOLID.values())
        | {PHECODES[k] for k in SITES}
    )
    allrows = read(folder, download)
    main = {k: r for k, r in allrows.items() if r[5] >= 100}
    family = {}
    for k in sorted(main, key=lambda x: (len(str(x)), x)):
        family.setdefault(int(k), k)
    variants = {
        "all": allrows,
        "families": {k: main[k] for k in family.values()},
        "new": {k: r for k, r in main.items() if k not in prior},
        "nonproliferative": {k: r for k, r in main.items() if not any(r[-2:])},
        "pgs": {k: r for k, r in main.items() if np.isfinite(r[4])},
    }
    result = {"plan": PLAN, "sizes": {k: len(v) for k, v in variants.items()}}
    for dest, name in enumerate(["Marshfield", "Vanderbilt"]):
        a = evaluate(main, dest, detail=True)
        a["omit"] = {
            key: evaluate({k: r for k, r in main.items() if r[0] != key}, dest)[
                "primary"
            ]
            for key in a["categories"]
        }
        a["penalties"] = [evaluate(main, dest, p)["primary"] for p in (0.01, 1.0)]
        a["sensitivity"] = {k: evaluate(v, dest) for k, v in variants.items()}
        a["neoplasms"] = evaluate(main, dest, hold="neoplasms")
        a["pass"] = bool(
            a["gain"]["primary"] > 5
            and min(
                *a["omit"].values(),
                *a["penalties"],
                a["centered"]["primary"],
                a["ranges"]["primary"][0],
            )
            > 0
            and a["permutation_tail"] < 0.025
        )
        result[name] = a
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
    path = HERE / "hospitals.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Hospital results changed")
        print("Hospital comparisons reproduced.")
    else:
        path.write_text(text)
