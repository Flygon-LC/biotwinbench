"""A forward score from symmetric sums with no individual reconstruction."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_serial import (
    best_symmetric,
    loss,
    reconstruct,
    step_matrix,
    update,
)
from studies.telomere.inheritance.evaluate import clean

from .sources import HERE, load

PLAN = "d186401493051312cb51c7b4b6ad8475bb5ce55e255411833ca1b76d83022031"
GROUPS = {
    "T": (1, 2, 3),
    "all": (0, 1, 2, 3),
    "omit_negative": (0, 2, 3),
    "omit_positive": (0, 1, 3),
    "omit_cd4": (0, 1, 2),
}


def operators(m, rho):
    R, _, Z = m
    own = np.diag(np.diag(Z))
    result = {"hold": np.zeros_like(R), "own": own}
    for name, ids in GROUPS.items():
        result[name] = step_matrix(4, ids, rho)
        c = step_matrix(4, ids, rho, start=R, change_cov=np.diag(Z))
        result[name + "_refit"] = c
        if name in ("T", "all"):
            # Outcome-dependent optimum along the one-dimensional residual direction.
            basis = (c - own) / rho
            w = np.sum(basis * (Z - own @ R)) / np.sum(basis * (basis @ R))
            result[name + "_optimal"] = own + w * basis
    result["symmetric"] = best_symmetric(m)
    return result


def gain(value, control):
    return 100 * (1 - value / control)


def scores(m, rho):
    W = operators(m, rho)
    losses = {k: loss(m, A) for k, A in W.items()}
    control = losses["own"]
    out = {
        "mse": losses,
        "gain_vs_own": {k: gain(v, control) for k, v in losses.items()},
    }
    out["matched_comparisons"] = {
        key: {k: gain(losses[key], v) for k, v in losses.items()}
        for key in ("T", "T_refit")
    }
    out["optimal_pull"] = {
        k: float(W[k + "_optimal"][1, 2] * (len(GROUPS[k]) - 1)) for k in ("T", "all")
    }
    residual = W["T_refit"] - W["own"]
    out["scrambled_mse"] = control + np.sum(residual * (residual @ m[0])) / 4
    return out


def witness(m, tilt):
    R, D, Z = m
    C = Z.copy()
    C[1, 2] += tilt
    C[2, 1] -= tilt
    block = np.block([[R, C], [C.T, D]])
    if np.linalg.eigvalsh(block)[0] < 1e-6:
        raise ValueError("Joint moments impossible")
    return block


def empirical(x, y):
    X = x - x.mean(0)
    Y = y - y.mean(0)
    s = X.std(0)
    X = X / s
    delta = Y / s - X
    n = len(X)
    C = X.T @ delta / n
    return X, delta, (X.T @ X / n, delta.T @ delta / n, (C + C.T) / 2)


def assay(file, rho):
    people = defaultdict(dict)
    with file.open(newline="") as f:
        for row in csv.DictReader(f):
            p = people[row["Person"]]
            t = row["Time"]
            if t in p:
                raise ValueError("Duplicate visit")
            p[t] = [float(row[k]) for k in ("qPCR", "TRF.Mean")]
    x, y = (np.log([p[t] for p in people.values()]) for t in ("1", "2"))
    if x.shape != (20, 2):
        raise ValueError("Unexpected panel")

    def compare(x, y):
        X, delta, m = empirical(x, y)
        R, D, Z = m
        moments = reconstruct(
            *(np.corrcoef(z.T) for z in [x, y, y - x]),
            np.diag(Z) / np.sqrt(np.diag(D)),
            np.diag(np.corrcoef(x.T, y.T)[:2, 2:]),
        )
        own = np.diag(np.diag(Z))
        A = step_matrix(2, (0, 1), rho, start=R, change_cov=np.diag(Z))
        direct = np.mean((X + delta - update(X, A)) ** 2)
        indirect = loss(moments, A)
        return direct, indirect, loss(moments, own)

    direct, indirect, base = compare(x, y)
    checks = np.array(
        [
            compare(x[ix], y[ix])
            for ix in np.random.default_rng(2910).integers(20, size=(5000, 20))
        ]
    )
    return {
        "n": len(x),
        "direct": direct,
        "recovered": indirect,
        "max_difference": float(abs(checks[:, 0] - checks[:, 1]).max()),
        "gain_vs_own": gain(indirect, base),
        "resample": np.percentile(
            gain(checks[:, 1], checks[:, 2]), [2.5, 97.5]
        ).tolist(),
    }


def scenarios(m, rho):
    results = []
    rng = np.random.default_rng(702)
    groups = ("T", "T_refit", "all_refit", "all_optimal")
    for tilt in (0.02, 0.16, 0.32):
        block = witness(m, tilt)
        link = operators(m, rho)["T_refit"]

        def channel(A, block=block):
            return np.diag(block[4:, 4:] + A @ m[0] @ A.T - 2 * A @ block[:4, 4:])

        per_target = gain(channel(link), channel(np.diag(np.diag(m[2]))))
        draws = rng.standard_normal((5000, 39, 8)) @ np.linalg.cholesky(block).T
        draws -= draws.mean(axis=1, keepdims=True)
        draws /= np.tile(draws[:, :, :4].std(axis=1, keepdims=True), (1, 1, 2))
        cov = draws.transpose(0, 2, 1) @ draws / 39
        R = cov[:, :4, :4]
        D = cov[:, 4:, 4:]
        C = cov[:, :4, 4:]
        Z = (C + C.transpose(0, 2, 1)) / 2
        # Refit diagonals on each simulated evaluation sample.
        I = np.eye(4)
        own = Z * I

        def mse(A, R=R, D=D, Z=Z):
            return (
                np.trace(D, axis1=1, axis2=2) + np.sum(A * (A @ R - 2 * Z), axis=(1, 2))
            ) / 4

        values = {"own": mse(own)}
        for name in ("T", "all"):
            A = step_matrix(4, GROUPS[name], 1.0)
            H = A - I * np.sum(A * R, axis=2)[:, :, None]
            coef = np.sum(H * (Z - own @ R), axis=(1, 2)) / np.sum(
                H * (H @ R), axis=(1, 2)
            )
            values[name] = mse(rho * A)
            values[name + "_refit"] = mse(own + rho * H)
            values[name + "_optimal"] = mse(own + coef[:, None, None] * H)
        limits = {}
        for a, b in [(k, "own") for k in groups] + [
            ("T_refit", "all_optimal"),
            ("T_refit", "all_refit"),
        ]:
            limits[a + "_vs_" + b] = np.percentile(
                gain(values[a], values[b]), [2.5, 50, 97.5]
            ).tolist()
        results.append(
            {
                "tilt": tilt,
                "min_eigenvalue": np.linalg.eigvalsh(block)[0],
                "per_target_gain": per_target.tolist(),
                "gaussian_ranges": limits,
            }
        )
    return results


def study(directory, download=False):
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    rho = json.loads((HERE.parent / "tissues/internal.json").read_text())["main"]["rho"]
    m = reconstruct(*load(directory, download))
    return {
        "plan": PLAN,
        "rho": rho,
        "n": 39,
        "scores": scores(m, rho),
        "hypothetical_equal_directions_min_eigenvalue": np.linalg.eigvalsh(
            np.block([[m[0], m[2]], [m[2], m[1]]])
        )[0],
        "scenarios": scenarios(m, rho),
        "two_assays": assay(directory.expanduser() / "twin.csv", rho),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    output = (
        json.dumps(
            clean(study(opts.directory, opts.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    dest = HERE / "results.json"
    if opts.check:
        if output != dest.read_text():
            raise SystemExit("Serial scores changed")
        print("Serial scores match.")
    else:
        dest.write_text(output)
