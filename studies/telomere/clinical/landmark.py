"""Conditional changes in state and independent, later endpoints."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from . import rna, sources
from .evaluate import HERE, clean

PLAN = "d0f0bb652f9c9c386d595d007c4204ee2cb14111096217cee8a12bbde44dd988"


def cohort(data, is_rna):
    if is_rna:
        x, t, z = data
        return x, t, z[:, :1]
    return data[:, :7], data[:, 12:16], data[:, 7:9]


def at(data, year):
    x, t, q = data
    rank = sim.percentiles(q[:, 0])
    marker = rank[:, None] if q.shape[1] == 1 else np.c_[rank, rank**2, q[:, 1]]
    alive, state = sim.landmark(t, year)
    y, w = sim.horizon(t[alive, 0], t[alive, 1], 5)
    keep = w > 0
    return x[alive][keep], state[keep], marker[alive][keep], y[keep]


def fits(a, b, detail):
    x, h, q, y = a
    z, g, r, _u = b
    train = {"base": x, "state": np.c_[x, h], "full": np.c_[x, h, q]}
    test = {"base": z, "state": np.c_[z, g], "full": np.c_[z, g, r]}
    if detail:
        train.update(
            history=h, markers=np.c_[x, q], interaction=np.c_[x, h, q, q * h[:, :1]]
        )
        test.update(
            history=g, markers=np.c_[z, r], interaction=np.c_[z, g, r, r * g[:, :1]]
        )
    models = {k: sim.fit(xx, y, np.ones(len(x))) for k, xx in train.items()}
    return {k: m.probability(test[k]) for k, m in models.items()}, models, test


def refits(train, test):
    rng = np.random.default_rng(949)

    def sample(d):
        n = len(d[0])
        idx = rng.integers(n, size=n)
        return at([v[idx] for v in d], 3)

    draws = []
    for _ in range(2000):
        a, b = sample(train), sample(test)
        if np.unique(a[-1]).size < 2 or not len(b[-1]):
            continue
        p, _, _ = fits(a, b, False)
        errors = {k: np.mean((v - b[-1]) ** 2) for k, v in p.items()}
        draws.append(
            [
                100 * (1 - errors[t] / errors[s])
                for s, t in [("base", "state"), ("state", "full")]
            ]
        )
    return {
        "draws": len(draws),
        "history": np.quantile(np.array(draws)[:, 0], [0.025, 0.975]).tolist(),
        "markers": np.quantile(np.array(draws)[:, 1], [0.025, 0.975]).tolist(),
    }


def report(train, test, year):
    a, b = at(train, year), at(test, year)
    x, g, _, u = b
    p, m, features = fits(a, b, True)
    w = np.ones(len(u))
    risk, stage = (x[:, 3], x[:, 2]) if x.shape[1] == 7 else (x[:, 7], x[:, 5])
    out = {
        "n_train": len(a[-1]),
        "n_test": len(u),
        "scores": {k: sim.measure(u, w, v) for k, v in p.items()},
        "improvement": {
            k + " vs " + base: sim.paired(u, w, p[base], p[k])
            for k, base in [
                ("state", "base"),
                ("full", "state"),
                ("markers", "base"),
                ("full", "history"),
                ("state", "history"),
                ("interaction", "full"),
            ]
        },
    }
    if year == 3:
        out["refits"] = refits(train, test)
        out["shuffle"] = {
            "state": sim.reassign(
                m["state"], features["state"], x.shape[1], 2 * risk + stage, u, w
            ),
            "full": sim.reassign(
                m["full"], features["full"], x.shape[1] + 2, 2 * risk + g[:, 0], u, w
            ),
        }
    return out


def run(folder, download=False):
    if sha256((HERE / "LANDMARK.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    us, eu = sources.load(folder, download)
    seq, validation, cog, _ = rna.load(folder, download)
    out = {"plan": PLAN}
    for k, s, t, expression in [
        ("COG to Europe", us, eu, False),
        ("Europe to COG", eu, us, False),
        ("SEQC to validation", seq, validation, True),
        ("SEQC to COG", seq, cog, True),
    ]:
        out[k] = {
            str(j): report(cohort(s, expression), cohort(t, expression), j)
            for j in [1, 2, 3]
        }
    f, r = out["COG to Europe"]["3"], out["Europe to COG"]["3"]
    for k, base in [("state", "base"), ("full", "state")]:
        key = k + " vs " + base
        a = f["improvement"][key]
        out["pass_" + k] = bool(
            a["gain"] > 5
            and a["range"][0] > 0
            and r["improvement"][key]["gain"] > 0
            and f["scores"][k]["auc"] > f["scores"][base]["auc"]
            and f["shuffle"][k]["tail"] < 0.025
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "landmark.json"
    if args.check:
        if content != path.read_text():
            raise SystemExit("Landmark analysis changed")
        print("Conditional follow-up checks reproduced.")
    else:
        path.write_text(content)
