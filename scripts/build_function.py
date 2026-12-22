"""Build aggregate organ-function moments. Raw XPT inputs stay outside the project."""

import argparse
import hashlib
import json
from pathlib import Path

from biotwinbench.simulators import aging

PANELS = {
    "knee": ((1999, ""), (2001, "_B")),
    "lung": ((2007, "_E"), (2009, "_F")),
    "grip": ((2011, "_G"), (2013, "_H")),
}
BLOOD = {
    "albumin": "LBXSAL",
    "hemoglobin": "LBXHGB",
    "rdw": "LBXRDW",
    "platelets": "LBXPLTSI",
    "lymphocytes": "LBDLYMNO",
    "neutrophils": "LBDNENO",
    "monocytes": "LBDMONO",
}
OUTCOMES = {"knee": "MSDPF", "lung": "SPXNFEV1", "grip": "MGDCGSZ"}


def names(task, suffix):
    names = ["DEMO" + suffix, "BMX" + suffix, "SMQ" + suffix]
    if task == "knee":
        return (
            names
            + ["MSX" + suffix]
            + (
                ["LAB18", "LAB25", "TELO_A"]
                if not suffix
                else ["L40_B", "L25_B", "TELO_B"]
            )
        )
    return names + [
        ("SPX" if task == "lung" else "MGX") + suffix,
        "BIOPRO" + suffix,
        "CBC" + suffix,
    ]


def read(directory, task, suffix, hashes):
    import numpy as np
    import pandas as pd

    cols = [
        "RIDAGEYR",
        "RIAGENDR",
        "BMXHT",
        "BMXWT",
        "SMQ020",
        "SMQ040",
        "SDMVPSU",
        "SDMVSTRA",
        OUTCOMES[task],
        *BLOOD.values(),
    ]
    cols += {
        "lung": ["SPXNQFV1"],
        "knee": ["MSDPFVEL", "MSDPFTR", "MSDNTR", "TELOMEAN"],
        "grip": ["MGDEXSTS"],
    }[task]
    people = None
    for name in names(task, suffix):
        path = directory / (name + ".xpt")
        with path.open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != hashes[name]:
                raise ValueError(f"File digest mismatch for {name}")
        a = pd.read_sas(path, format="xport", encoding="ISO-8859-1")
        a.columns = a.columns.str.upper()
        a = a.set_index("SEQN", verify_integrity=True)
        if a.index.hasnans:
            raise ValueError(f"Missing identifier in {name}")
        a = a.loc[:, [k for k in cols if k in a.columns]]
        if people is None:
            people = a
        else:
            if not a.index.isin(people.index).all():
                raise ValueError(f"Unknown survey participant in {name}")
            people = people.join(a, how="left", validate="one_to_one")
    a = people.loc[people.RIDAGEYR.between(50, 69)].copy()
    counts = {"age_eligible": len(a)}
    ok = a[OUTCOMES[task]].gt(0)
    if task == "knee":
        ok &= a.MSDPFVEL.between(55, 65) & a.MSDPFTR.isin([4, 5, 6]) & a.MSDNTR.eq(6)
    elif task == "grip":
        ok &= a.MGDEXSTS.eq(1)
    else:
        ok &= a.SPXNQFV1.isin(["A", "B"])
    counts["outcome_eligible"] = int(ok.sum())
    ok &= (
        a.SMQ020.eq(2) | (a.SMQ020.eq(1) & a.SMQ040.isin([1, 2, 3]))
    ) & a.RIAGENDR.isin([1, 2])
    ok &= a.BMXHT.gt(0) & a.BMXWT.gt(0)
    counts["body_eligible"] = int(ok.sum())
    for name, col in BLOOD.items():
        ok &= (
            a[col].ge(0)
            if name in ("lymphocytes", "neutrophils", "monocytes")
            else a[col].gt(0)
        )
    if task == "knee":
        ok &= a.TELOMEAN.gt(0)
    a = a.loc[ok].copy()
    counts["complete"] = len(a)
    if len(a) < 100:
        raise ValueError("Insufficient complete cases")
    a["current"] = (a.SMQ020.eq(1) & a.SMQ040.isin([1, 2])).astype(float)
    a["former"] = (a.SMQ020.eq(1) & a.SMQ040.eq(3)).astype(float)
    if not np.isfinite(
        a.drop(columns=["SMQ040", "SPXNQFV1"], errors="ignore").values
    ).all():
        raise ValueError("Nonfinite measurement")
    return a, counts


def clocks():
    trajectory = aging.simulate(
        feedback="combined", arm="original", seed=42, steps_per_year=12, end_age=69
    )["trajectory"]
    return {
        task: {
            r["age"]: r["tissues"][org]["persistent"]
            for r in trajectory
            if r["age"] >= 50
        }
        for task, org in (
            ("knee", "musculoskeletal"),
            ("grip", "musculoskeletal"),
            ("lung", "pulmonary"),
        )
    }


def blocks(a, task, clock):
    import numpy as np

    age = (a.RIDAGEYR.values - 60) / 10
    sex = a.RIAGENDR.values - 1
    height = (a.BMXHT.values - 170) / 10
    weight = (a.BMXWT.values - 75) / 20
    x = np.column_stack(
        [
            np.ones(len(a)),
            sex,
            age,
            age**2,
            height,
            weight,
            weight**2,
            sex * age,
            sex * height,
            sex * weight,
            a.current,
            a.former,
        ]
    )
    b = a[[*BLOOD.values()] + (["TELOMEAN"] if task == "knee" else [])].to_numpy()
    t = np.column_stack([age, a.RIDAGEYR.map(clock)])
    return x, b, t, a[OUTCOMES[task]].values


def transform(train, test, task, clock):
    """Use only the earlier cycle to estimate all transformations."""
    import numpy as np

    x, b, t, y = blocks(train, task, clock)

    def design(blood, modifiers):
        z = np.clip((blood - b.mean(axis=0)) / b.std(axis=0), -4, 4)
        u = (modifiers - t.mean(axis=0)) / t.std(axis=0)
        return np.column_stack([z, z * u[:, 0:1], z * u[:, 1:2]])

    h = design(b, t)
    coefs = np.linalg.lstsq(x, np.column_stack([y, h]), rcond=None)[0]
    scales = np.sqrt(np.mean((np.column_stack([y, h]) - x @ coefs) ** 2, axis=0))
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Degenerate input")

    def apply(a):
        xx, bb, tt, yy = blocks(a, task, clock)
        residual = (np.column_stack([yy, design(bb, tt)]) - xx @ coefs) / scales
        return residual, yy

    return apply(train), apply(test), float(scales[0])


def moments(data, scale):
    import numpy as np

    z, y = data
    n = len(y)
    return {
        "n": n,
        "sd": round(float(np.std(y)), 10),
        "scale": round(scale, 10),
        "cross": np.round(z.T @ z / n, 12).tolist(),
    }


def build(directory, hashes):
    clocks_by_task = clocks()
    development = {}
    external = {}
    counts = {}
    for task, ((_, a), (_, b)) in PANELS.items():
        train, n1 = read(directory, task, a, hashes)
        test, n2 = read(directory, task, b, hashes)
        if not train.index.intersection(test.index).empty:
            raise ValueError("Overlapping survey cycle identifiers")
        fit, held, scale = transform(train, test, task, clocks_by_task[task])
        development[task] = moments(fit, scale)
        external[task] = moments(held, scale)
        counts[task] = [n1, n2]
    return development, {"panels": external, "counts": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    fit, held = build(
        args.directory, json.loads((args.archive / "sources.json").read_bytes())
    )
    import numpy as np

    frozen = json.loads((args.archive / "external.json").read_bytes())
    if held["counts"] != frozen["counts"]:
        raise SystemExit("Eligibility counts changed")
    development = json.loads((args.archive / "packet.json").read_bytes())["development"]
    for actual, expected in ((fit, development), (held["panels"], frozen["panels"])):
        for task in PANELS:
            if actual[task]["n"] != expected[task]["n"]:
                raise SystemExit(f"Size changed for {task}")
            for field in ("scale", "sd", "cross"):
                np.testing.assert_allclose(
                    actual[task][field], expected[task][field], rtol=0, atol=1e-9
                )
    print("All six panels reproduced")
