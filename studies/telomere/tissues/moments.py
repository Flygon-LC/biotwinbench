"""Secondary algebra check using published, rounded R-squared values only."""

import argparse
import itertools
import json

import numpy as np

from biotwinbench.simulators.tissue_telomeres import conditional_weight, source_weight

from .evaluate import HERE, clean

# Daniali et al. 2013, doi:10.1038/ncomms2602, Figs 1 and 3. Order is
# age vs each tissue, then LM LF LS MF MS FS. Positive tissue pair slopes.
TISSUES = ("leukocytes", "muscle", "fat", "skin")
R2 = np.array([0.17, 0.12, 0.13, 0.13, 0.71, 0.69, 0.69, 0.59, 0.51, 0.71])


def matrix(r2, age=True):
    r = np.eye(4)
    r[np.triu_indices(4, 1)] = np.sqrt(r2[4:])
    r += np.triu(r, 1).T
    if age:
        v = -np.sqrt(r2[:4])
        r -= np.outer(v, v)
        sd = np.sqrt(np.diag(r))
        r /= np.outer(sd, sd)
    if np.linalg.eigvalsh(r).min() < 0:
        raise ValueError("incompatible moments")
    return r


def risk(r, rho):
    values = {}
    for i, name in enumerate(TISSUES):
        inputs = [j for j in range(4) if j != i]
        sources = r[np.ix_(inputs, inputs)]
        local = source_weight(sources)

        def mse(weight, i=i, inputs=inputs):
            b = np.zeros(4)
            b[inputs] = weight
            b[i] = -1.0
            return b @ r @ b

        values[name] = {
            "frozen": mse(conditional_weight(rho, 3)),
            "recalibrated": mse(local),
            "average": mse(1 / 3),
            "single": np.mean([mse(np.eye(3)[j] * rho) for j in range(3)]),
        }
    return {k: np.mean([v[k] for v in values.values()]) for k in values[TISSUES[0]]}


def run():
    rho = json.loads((HERE / "internal.json").read_text())["main"]["rho"]
    checks = [
        risk(matrix(R2 + 0.005 * np.array(signs)), rho)
        for signs in itertools.product((-1, 1), repeat=10)
    ]
    main = risk(matrix(R2), rho)
    return {
        "doi": "10.1038/ncomms2602",
        "participants": 87,
        "age_adjusted": main,
        "unadjusted": risk(matrix(R2, False), rho),
        "rounding_corners": {
            k: [min(x[k] for x in checks), max(x[k] for x in checks)] for k in main
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    x = clean(run())
    if p.parse_args().check:
        if x != json.loads((HERE / "moments.json").read_text()):
            raise SystemExit("Mismatch with archive")
        print("Published matrix replay matches.")
    else:
        print(json.dumps(x, indent=2, allow_nan=False))
