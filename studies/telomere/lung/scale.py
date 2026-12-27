"""Scale transfer sensitivity. No additional study population is claimed."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_lung as sim

from . import evaluate as ev
from .sources import load

PLAN = "d9941f41c4e7b2fa007e307057f667392897461f466131897bd6f4a0f0b4f637"


def run_once(a, counts, original):
    use = counts > 0
    w = counts[use]
    t, y, x = a[use, :3].T
    p = sim.Pairs(t, y, w)
    u = 4 * sim.burden(x, w)
    log = sim.power_link(x)
    models = {
        "dallas": p.predict(log, np.e),
        "chicago": p.predict(sim.power_link(x, 0.11), np.e),
        "sf": p.predict(sim.power_link(x, 0.13), np.e),
        "upper": p.predict(sim.power_link(x, 1.15), np.e),
        "base10": p.predict(sim.power_link(x, base=10), np.e),
        "base2": p.predict(sim.power_link(x, base=2), np.e),
        "quartile": p.predict(np.floor(u)),
        "fixed": p.predict(original[use]),
        "log_fit": p.fit(np.log(x[:, None]) / 0.25),
        "order_fit": p.fit_differences(np.sign(x[p.j] - x[p.i])[:, None]),
    }
    if a.shape[1] == 4:
        models["blood"] = p.predict(sim.power_link(a[use, 3]), np.e)
    out = {k: p.score(z)["error"] for k, z in models.items()}
    stats = {k + " vs flat": 100 * (1 - 4 * z) for k, z in out.items()}
    for k in ("log_fit", "order_fit", "quartile"):
        stats["dallas vs " + k] = 100 * (1 - out["dallas"] / out[k])
    for key, arr in [
        ("dallas", log),
        ("quartile", np.floor(u) * np.log(1.55)),
        ("median", (u >= 2) * np.log(2.24)),
    ]:
        stats[key + " risk"] = sim.risk_gain(t, y, w, arr)
    if "blood" in out:
        stats["dallas vs blood"] = 100 * (1 - out["dallas"] / out["blood"])
    return stats


def analyze(a):
    n = len(a)
    w = np.ones(n)
    q = np.floor(4 * sim.burden(a[:, 2], w))
    scores = run_once(a, w, q)
    rng = np.random.default_rng(144)
    boot = []
    for _ in range(2000):
        try:
            boot.append(run_once(a, rng.multinomial(n, w / n), q))
        except sim.NoComparisons:
            pass
    if len(boot) < 1800:
        raise ValueError("Too many invalid draws")
    omissions = [run_once(a, w - v, q) for v in np.eye(n)]

    def span(seq, prob):
        return {k: np.quantile([v[k] for v in seq], prob).tolist() for k in scores}

    return {
        "values": scores,
        "valid": len(boot),
        "bounds": span(boot, [0.025, 0.975]),
        "deletions": span(omissions, [0, 1]),
    }


def run(folder):
    if sha256((ev.HERE / "SCALE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data = load(folder)
    a = analyze(data["lung"])
    return {
        "plan": PLAN,
        "lung": a,
        "paired": analyze(data["paired"]),
        "met": bool(
            min(
                a["bounds"][k][0]
                for k in (
                    "dallas vs flat",
                    "dallas vs log_fit",
                    "dallas vs order_fit",
                    "dallas risk",
                )
            )
            > 0
            and a["deletions"]["dallas vs flat"][0] > 0
            and min(a["values"][k + " vs flat"] for k in ("base2", "base10")) > 0
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = ev.HERE / "scale.json"
    payload = json.dumps(ev.clean(run(args.folder)), allow_nan=False, indent=2) + "\n"
    if args.check:
        if out.read_text() != payload:
            raise ValueError("Study changed")
        print("Scale and risk-set comparisons reproduced.")
    else:
        out.write_text(payload)
