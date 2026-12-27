"""Refit both final regressions from three public aggregate matrices. No packages."""

import json
from pathlib import Path

ROOT = Path(__file__).parent


def solve(train, n):
    """Gaussian elimination with partial pivoting. Exclude the last two features for the refit."""
    a = [r[:n] + r[-1:] for r in train[:n]]
    for j in range(n):
        i = max(range(j, n), key=lambda i: abs(a[i][j]))
        a[i], a[j] = a[j], a[i]
        if abs(a[j][j]) < 1e-12:
            raise ValueError("singular matrix")
        a[j] = [v / a[j][j] for v in a[j]]
        for i in range(n):
            if i != j:
                a[i] = [v - a[i][j] * t for v, t in zip(a[i], a[j], strict=True)]
    return [r[-1] for r in a] + [0.0] * (9 - n)


def mse(a, b):
    v = [*b, -1.0]
    return sum(
        x * y * c
        for x, row in zip(v, a, strict=True)
        for y, c in zip(v, row, strict=True)
    )


def replay():
    d = json.loads((ROOT / "moments.json").read_text())
    results = json.loads((ROOT / "shared.json").read_text())
    own, full = [solve(d["train"]["joint"], n) for n in (7, 9)]
    output = {}
    for name in ("153470", "87411"):
        a = d[name]["joint"]
        expected = results["reports"][name]["scores"]["telomere"]
        values = {}
        for w in (-1, 0, 0.5, 1, 2):
            beta = [x + w * (y - x) for x, y in zip(own, full, strict=True)]
            error = mse(a, beta)
            if (
                w in (0, 1)
                and abs(error - expected["mse"]["mapped" if w else "refit"]) > 1.0e-7
            ):
                raise ValueError("forecast check failed")
            values[w] = 100 * (1 - error / mse(a, own))
        output[name] = values
    return output


if __name__ == "__main__":
    for k, v in replay().items():
        print(f"GSE{k} · relative reduction in squared error after refitting")
        print("   ".join(f"{w:g}× {gain:+.3f}%" for w, gain in v.items()))
