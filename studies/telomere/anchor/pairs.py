"""Use the same fit to predict both members of each omitted pair."""

import json
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_anchor import scatter, template_rule
from biotwinbench.simulators.telomere_profiles import nested

from .check import verify
from .evaluate import gain, loss, rules
from .pattern import patterns
from .sources import load


def double_omit(x):
    out = []
    for i, j in combinations(range(len(x)), 2):
        mask = (np.arange(len(x)) != i) & (np.arange(len(x)) != j)
        errors = []
        for k in range(x.shape[1]):
            available = np.delete(x, k, axis=1)
            beta, _ = nested(available[mask], x[mask, k])
            errors.append((available[i] - available[j]) @ beta - (x[i, k] - x[j, k]))
        out.append(errors)
    return np.array(out)


def run(folder):
    if (
        sha256(Path(__file__).with_name("PAIRS.md").read_bytes()).hexdigest()
        != "436601db1f691597e7d72ff73c5bbb79f2c5daa213b3dfb5bf9cb91b1bb278ea"
    ):
        raise ValueError("pairs plan changed")
    s, x = load(folder)
    v = verify(folder / "11265777.xml")
    b = rules(scatter(*s))
    pred = {
        "average": x @ b["average"].T,
        "carrier": template_rule(x, patterns(folder)["carrier"]),
        "linked": x @ b["linked"].T,
        "constant": np.zeros_like(x),
    }
    for k, z in v.items():
        for key in ["raw", "pair"]:
            if abs(float(Fraction(z[key])) - loss(pred[k] - x, key == "raw")) > 1e-12:
                raise ArithmeticError(k)
    err = double_omit(x)
    ref = np.mean(err**2)
    return {
        "exact": v,
        "double_omission_rmse": float(np.sqrt(ref)),
        "difference_rmse": {k: float(np.sqrt(loss(z - x))) for k, z in pred.items()},
        "gain": {k: float(gain(loss(z - x), ref)) for k, z in pred.items()},
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
