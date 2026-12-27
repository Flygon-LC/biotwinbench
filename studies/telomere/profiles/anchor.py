"""Identification and its limits with a fifth measured cell group."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_profiles import anchor, covariance, dual

from .sources import load


def test_sheet(x, sex, rng, n=5000):
    a = x[:, [2, 3, 4, 6, 5]]
    ok = (x[:, 0] >= 18) & np.isfinite(x).all(1)
    y = a[ok]
    h = np.column_stack((x[ok, 0], sex[ok]))
    report = {"n": len(y)}
    for key, use in [("raw", False), ("adjusted", True)]:
        point = anchor(y, h if use else None)
        samples = []
        for start in range(0, n, 100):
            ix = rng.integers(len(y), size=(min(n - start, 100), len(y)))
            samples.extend(anchor(y[ix], h[ix] if use else None))
        report[key] = np.column_stack(
            (point, np.percentile(samples, [2.5, 97.5], axis=0).T)
        ).tolist()
    return report


def run(folder):
    from studies.telomere.hematology.sources import load as blood

    if (
        sha256(Path(__file__).with_name("ANCHOR.md").read_bytes()).hexdigest()
        != "70fe3136880d4789fcb5e6eb601096fa036b47765cc821e8780fc083e11ad327"
    ):
        raise ValueError("anchor plan changed")
    sheets, delta, _ = load(folder)
    theta, rules, residual = dual(covariance(*sheets))
    x = delta[:, :4]
    scores = np.sqrt(((x - x @ rules.swapaxes(-2, -1)) ** 2).mean((-1, -2)))
    rng = np.random.default_rng(7195)
    tests = {key: test_sheet(*v, rng) for key, v in blood(folder).items()}
    passed = [
        all(
            s[k][i + j][1] > 0
            for s in tests.values()
            for k in ("raw", "adjusted")
            for j in (0, 2)
        )
        for i in range(2)
    ]
    return {
        "rules": rules.tolist(),
        "components": theta.tolist(),
        "max_weight_gap": float(np.abs(rules[0] - rules[1]).max()),
        "distance_residual_norm": residual,
        "rmse": scores.tolist(),
        "columns": ["NK", "MB", "NK_reverse", "MB_reverse", "sum"],
        "sheets": tests,
        "passed": passed,
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
