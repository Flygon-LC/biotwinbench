"""Does the same omitted participant reverse the comparison across training folds?"""

from hashlib import sha256

import numpy as np

from .weight import HERE, coefficients, m, panel, read, truth

PLAN = "94ac45a017e402e19855a364a1f4a6ea6665a7ecd1b354c0942318f4c4dca3d7"


def terms(a, b, z, seed):
    u, v = coefficients(a, b, z, "change", seed), coefficients(b, a, z, "change", seed)
    return np.array([np.vstack(u), np.vstack([v[1], v[0], v[2]])])


def locked(a, b, z, seed, omit, omit_test):
    dx, dy = a.designs(z, True), b.designs(z, True)
    y = truth(a, "change")
    err = []
    for k in ["history", "identity"]:
        _, pick = m.predict(dx[k], dy[k], y, a.person, a.weights(), seed)
        joined = tuple(
            None if x is None else np.vstack([x, t])
            for x, t in zip(dx[k], dy[k], strict=True)
        )
        p = m.path(
            joined,
            y,
            a.weights(np.arange(a.size) != omit),
            np.arange(len(a.person) + len(b.person)) >= len(a.person),
        )[:, pick]
        w = b.weights(np.arange(b.size) != omit_test)
        err.append(w @ (truth(b, "change") - p) ** 2)
    return float(100 * (1 - err[1] / err[0]))


def build(folder, download=False):
    if sha256((HERE / "REPEAT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    keys, z, people = read(folder, download)
    a, b = [panel(r, keys) for r in people]
    out = {"plan": PLAN, "seeds": []}
    for seed in range(6001, 6022):
        row = terms(a, b, z, seed)
        gain = row[:, :, 0] - row[:, :, 1]
        mask = np.max(gain[:, :-1], axis=0) < 0
        if seed == 6001:
            if mask.sum() != 1:
                raise ValueError("Expected one reversal")
            j = int(np.argmax(mask))
            mix = np.linspace(0, 1, 101)[:, None, None]
            curves = row[:, [-1, j], 0] * mix - row[:, [-1, j], 1] * mix**2
            out["curve"] = curves.round(6).tolist()
            revised = terms(a, panel(people[1], keys, recount=True), z, seed)
            out["recount"] = (revised[:, [-1, j], 0] - revised[:, [-1, j], 1]).tolist()
        i = j - a.size
        out["seeds"].append(
            {
                "seed": seed,
                "original": gain[:, -1].tolist(),
                "dropped": gain[:, j].tolist(),
                "frozen": [locked(a, b, z, seed, j, i), locked(b, a, z, seed, i, j)],
                "possible": bool(mask.any()),
            }
        )
    return out
