"""Decompose archived longitudinal scores using only public aggregate tables."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.challenge import transfer_engine as engine
from studies.telomere.inheritance.evaluate import clean

HERE = Path(__file__).parent
ROOT = HERE.parents[2] / "evals/transfer_v3"
PLAN = "85429a70b237809e8a5d97d4b8ff7c29f252d678ba6b08284156eab5541dca5d"


def static_fit(history, n):
    """Estimate each target's last value from the history of the other channels."""
    w = len(history)
    out = np.zeros((n, w))
    for k in range(n):
        keep = np.array([0] + [i for i in range(1, w) if (i - 1) % n != k])
        a = history[np.ix_(keep, keep)] + np.diag(0.1 * (keep != 0))
        out[k, keep] = np.linalg.solve(a, history[keep, w - n + k])
    return out


def account(m, p0, p1, ref, start, end):
    def loss(coef, t):
        e = coef - t
        return e @ m @ e

    b = loss(ref, end)
    a = loss(p0, end)
    c = loss(p1, end)
    factor = 100 * b / ((b + a) * (b + c))
    base = engine.points(b, a)
    score = engine.points(b, c)
    origin = (loss(p0, start) - loss(p1, start)) * factor
    change = 2 * ((p1 - p0) @ m @ (end - start)) * factor
    if abs(score - base - origin - change) > 1e-8:
        raise ValueError("Point decomposition failed")
    return np.array([score, score - base, origin, change])


def load_maps():
    if sha256((HERE / "ARCHIVE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Record changed")
    packet, mom, board = [
        json.loads((ROOT / (k + ".json")).read_text())
        for k in ("packet", "moments", "results")
    ]
    matrices = {k: np.array(v["moment"]) for k, v in mom.items()}
    maps = {}
    for entry in board["controls"] + board["rows"]:
        slug = entry["slug"]
        if entry["score"] is None:
            continue
        control = slug if slug in engine.CONTROLS else None
        ans = (
            engine.starter(packet)
            if control
            else json.loads((ROOT / "submissions" / (slug + ".json")).read_text())
        )
        result, _ = engine.evaluate(
            packet, {k: m.tolist() for k, m in matrices.items()}, ans, control
        )
        if result != {k: entry[k] for k in ("score", "parts")}:
            raise ValueError("Score mismatch")
        maps[slug] = engine.predictions(packet, ans, control)
    return packet, matrices, maps


def audit():
    packet, matrices, maps = load_maps()
    out = {}
    for hide in [True, False]:
        results = {}
        for key in engine.PANELS:
            p = packet["panels"][key]
            n = len(p["channels"])
            h = n * p["steps"]
            w = h + 1
            m = matrices[key]
            identity = np.eye(len(m))
            static = static_fit(np.asarray(p["moment"])[:w, :w], n)
            for j in range(h):
                start = identity[w - n + j % n]
                end = identity[w + j]
                preds = {
                    name: np.asarray(value[key][j + h * hide]) + end
                    for name, value in maps.items()
                }
                if hide:
                    preds["static"] = np.r_[static[j % n], np.zeros(h)]
                for model, v in preds.items():
                    if v[w:].any() or (hide and v[1 + j % n : w : n].any()):
                        raise ValueError("Hidden variable used")
                    if model in ("reference", "trend"):
                        continue
                    row = account(m, preds["local"], v, preds["reference"], start, end)
                    results.setdefault(model, {}).setdefault(key, []).append(row)
        combined = {}
        for model, x in results.items():
            v = np.array([np.mean(x[k], 0) for k in engine.PANELS])
            weights = np.array([engine.WEIGHTS[k] for k in engine.PANELS])
            drops = np.stack(
                [
                    np.average(
                        v, axis=0, weights=weights * (np.arange(len(weights)) != i)
                    )
                    for i in range(len(weights))
                ]
            )

            def format_values(a):
                return dict(
                    zip(["points", "gain", "starting", "change"], a, strict=True)
                )

            combined[model] = {
                "summary": format_values(np.average(v, axis=0, weights=weights)),
                "panels": {
                    k: format_values(val)
                    for k, val in zip(engine.PANELS, v, strict=True)
                },
                "drop_low": format_values(drops.min(0)),
                "drop_high": format_values(drops.max(0)),
            }
        out["hidden" if hide else "full"] = combined
    return {"plan": PLAN, "checked_rows": len(maps), **out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = json.dumps(clean(audit()), indent=2, allow_nan=False) + "\n"
    path = HERE / "archive.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Archive analysis changed")
        print("Archived equations, scores and decomposition match.")
    else:
        path.write_text(text)
