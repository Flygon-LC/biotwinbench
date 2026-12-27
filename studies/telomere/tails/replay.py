"""Refit all primary copy models from grouped second moments only."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_tails as m
from studies.telomere.boundary import sources

from . import evaluate as e

PATH = e.HERE / "moments.json"


def pack(data):
    train, test = (m.make(data[k], False) for k in ("nanopore", "fiber"))
    folds = np.unique(train.sample, return_inverse=True)[1] % 5

    def summary(p, keep):
        n = len(set(p.sample[keep]))
        x = np.column_stack([p.x[keep], p.y[keep]])
        if n < 8:
            raise ValueError("Too few samples for an aggregate")
        return {
            "count": n,
            "second": ((x.T * m.weights(p.sample[keep])) @ x).round(14).tolist(),
        }

    fixed = {}
    for name in m.MODELS:
        z = test.design(name) @ m.ridge(train.design(name), train.y, train.sample)
        delta = (np.clip(z, -0.5, 0.5) - test.y[:, None]) ** 2 - (
            z - test.y[:, None]
        ) ** 2
        fixed[name] = (m.weights(test.sample) @ delta).round(14).tolist()
    return {
        "folds": [summary(train, folds == f) for f in range(5)],
        "transfer": summary(test, np.ones(len(test.sample), bool)),
        "clipping": fixed,
    }


def fit_grid(grouped, cols):
    idx = cols + [-1]
    blocks = np.array([g["second"] for g in grouped])[:, idx][:, :, idx]
    n = np.array([g["count"] for g in grouped])

    def fit_at(x):
        gram = x[:-1, :-1]
        return np.stack(
            [
                np.linalg.solve(gram + r * np.diag(np.diag(gram)), x[:-1, -1])
                for r in m.GRID
            ]
        )

    total = np.einsum("i,ijk->jk", n, blocks)
    errors = np.zeros(len(m.GRID))
    for num, block in zip(n, blocks, strict=True):
        beta = fit_at(total - num * block)
        errors += num * risk(beta, block)
    return errors / n.sum(), fit_at(total)


def risk(beta, block):
    full = np.column_stack((beta, -np.ones(len(beta))))
    return ((full @ block) * full).sum(axis=1)


def verify(bundle, report):
    output = {}
    for name, cols in m.MODELS.items():
        errors, coefs = fit_grid(bundle["folds"], cols)
        chosen = errors.argmin()
        idx = cols + [-1]
        target = np.array(bundle["transfer"]["second"])[np.ix_(idx, idx)]
        losses = risk(coefs, target) + bundle["clipping"][name]
        expected = report["scores"][name]["rmse_pp"]
        if (
            m.GRID[chosen] != report["penalty"][name]
            or abs(100 * np.sqrt(losses[chosen]) - expected) > 1e-6
        ):
            raise ValueError("Moment refit mismatch for " + name)
        output[name] = (chosen, losses, errors)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    e.check_plan()
    if args.cache:
        data = sources.load(args.cache, False)
        text = json.dumps(pack(data), sort_keys=True, indent=2) + "\n"
        if args.save:
            with PATH.open("x") as out:
                out.write(text)
        if text != PATH.read_text():
            raise ValueError("Source moments mismatch")
    report = json.loads((e.HERE / "results.json").read_text())["copies"]["main"]
    grid = verify(json.loads(PATH.read_text()), report)
    print("Test RMSE in percentage points. * selected on development groups")
    print("model        " + "".join(f"{v:8g}" for v in m.GRID))
    for name, (chosen, loss, _) in grid.items():
        print(
            f"{name:13s}"
            + "".join(
                f"{100 * np.sqrt(x):7.2f}" + ("*" if j == chosen else " ")
                for j, x in enumerate(loss)
            )
        )


if __name__ == "__main__":
    main()
