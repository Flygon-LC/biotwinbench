"""Check order certificates independently using bipartite matching."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from studies.telomere.landmark.order import certificate, summary
from studies.telomere.landmark.source import PIXELS, read, replicates


def check(a, b, m, eps):
    def size(u):
        return int((maximum_bipartite_matching(csr_matrix(u)) >= 0).sum())

    costs = a[:, None] - b[None, :] - 2 * eps
    cert = certificate(a, b, m, eps)
    for rec in cert:
        t = rec["lower"]
        k = m - rec["rank"] + 1
        if not size(costs < t - 1e-10) < k <= size(costs <= t + 1e-10):
            raise ArithmeticError("matching mismatch")
    return [round(p["lower"], 7) for p in cert]


def audit(cache, download, results):
    if (
        sha256(Path(__file__).with_name("ORDER.md").read_bytes()).hexdigest()
        != "a2a3dce9904e46f3e0377dde03cdd9bf3428589e89404241056b78ce3bafe8e6"
    ):
        raise ValueError("plan changed")
    _, y, z = read(cache, download)
    out = {}
    for m in range(7, 11):
        d = {}
        for pixels in (0, 2):
            eps = pixels / PIXELS
            d[str(pixels)] = check(y, z, m, eps)
            counts = summary(y, z, m, eps)
            if [counts["minimum_falls"], counts["maximum_falls"]] != results[str(m)][
                f"none_{pixels}"
            ]["drops"]:
                raise ArithmeticError("count mismatch")
        out[str(m)] = d
    dup = replicates(cache, download)
    out["duplicates"] = {
        "n": len(dup),
        "median": round(float(np.median(dup)), 6),
        "at_least_largest_floor": int((dup >= out["9"]["2"][0]).sum()),
    }
    out["radius_px"] = round(PIXELS * certificate(y, z, 9)[2]["lower"] / 2, 6)
    return out
