"""Independent check of the primary swap with normal equations and explicit pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .batch import FILE, FILES


def direct(a, b, test, penalty):
    mean = a.mean(0)
    sd = a.std(0)
    sd[sd < 1e-10] = np.inf
    x = (a - mean) / sd
    mat = x.T @ x / len(b) + penalty * np.eye(a.shape[1])
    coef = np.linalg.solve(mat, x.T @ (b - b.mean()) / len(b))
    return b.mean() + (test - mean) / sd @ coef


def choose(a, y, groups):
    best = (float("inf"), None)
    for penalty in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        loss = 0.0
        for group in set(groups):
            mask = groups == group
            pred = direct(a[~mask], y[~mask], a[mask], penalty)
            loss += np.sum((pred - y[mask]) ** 2)
        best = min(best, (loss, penalty))
    return best[1]


def audit(path):
    import pyreadstat

    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[FILE][1]:
        raise ValueError("Bad source digest")
    keys = [
        "Wave",
        "Tissue",
        "ParticipantID",
        "Age",
        "Gender",
        "FamilyID",
        "AssayNumber",
        "TS_Raw_RGc",
        "TS_Adj_RGc",
    ]
    data, _ = pyreadstat.read_sav(str(path), usecols=keys, output_format="dict")
    people = {}
    for wave, tissue, person, age, gender, family, batch, r, a in zip(
        *(data[k] for k in keys), strict=True
    ):
        if wave == 7:
            record = people.setdefault((person, family, batch, age, gender), {})
            if tissue in record:
                raise ValueError("Duplicate")
            record[tissue] = np.log([r, a])
    pairs = [
        (f, g, age, gender, *v[5], *v[6])
        for (_, f, g, age, gender), v in people.items()
        if len(v) == 2
    ]
    if len(pairs) != 70:
        raise ValueError("Row count mismatch")
    d = np.array(pairs)
    f, g = d[:, :2].T
    table = json.loads(Path(__file__).with_name("swap.json").read_text())
    for name, a in [("RGc", 0), ("adjusted", 1)]:
        for k, j in [("blood", 4), ("cheek", 6)]:
            losses = []
            z = d[:, 2:4]
            x = d[:, 10 - j + a]
            y = d[:, j + a]
            full = np.c_[z, x]
            for group in set(g):
                tr = g != group
                if set(f[tr]) & set(f[~tr]):
                    raise ValueError("Family overlap")
                p = choose(z[tr], y[tr], g[tr])
                q = choose(full[tr], y[tr], g[tr])
                for i in np.flatnonzero(~tr):
                    others = [x[l] for l in np.flatnonzero(~tr) if f[l] != f[i]]
                    if not others:
                        continue
                    baseline = direct(z[tr], y[tr], z[i], p)
                    source = np.array([[*z[i], v] for v in [x[i], *others]])
                    errors = (direct(full[tr], y[tr], source, q) - y[i]) ** 2
                    losses.append(
                        [(baseline - y[i]) ** 2, errors[0], errors[1:].mean()]
                    )
            if len(losses) != 68:
                raise ValueError("Score count mismatch")
            np.testing.assert_allclose(
                np.mean(losses, 0), table[name][k]["mse"], rtol=0, atol=5.1e-8
            )
    print("Twelve error estimates match using a separate reader and regression solver.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    audit(p.parse_args().directory / FILE)
