"""Test if a forecast learns more than reconstruction and shared drift."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .archive import HERE, clean, load_maps, static_fit
from .paired import DRAWS, PANELS, aggregate, inputs, interval, vectors

PLAN = "568e2508151ecf4e37c9c21da8217fafce734758e98c07a4dfa4a932b2a56b29"


def masked_maps(m, n):
    w = (len(m) + 1) // 2
    h = w - 1
    starts = w - n + np.arange(h) % n
    end = np.arange(w, w + h)
    static = np.tile(static_fit(m[:w, :w], n), (h // n, 1))
    group = static.copy()
    group[:, 0] += m[0, end] - m[0, starts]
    dynamic = group.copy()
    for j, i in enumerate(starts):
        keep = [k for k in range(1, w) if (k - i) % n]
        mu = m[0, keep]
        cov = m[np.ix_(keep, keep)] - np.outer(mu, mu)
        b = m[keep, w + j] - m[keep, i] - mu * (m[0, w + j] - m[0, i])
        coeff = np.linalg.solve(cov + np.eye(len(mu)) * 0.1, b)
        dynamic[j, keep] += coeff
        dynamic[j, 0] -= mu @ coeff
    return static, group, dynamic


def compare(errors, weights, channels):
    raw = {s: weights @ (e**2) for s, e in errors.items()}
    centered = {
        s: raw[s] - (weights @ e) ** 2 / weights.sum(1, keepdims=True)
        for s, e in errors.items()
    }
    stats = {}
    points = {}
    for mode, losses in [("observed", raw), ("centered", centered)]:
        base = losses["reference"]
        by = {s: 100 * base / (base + d) for s, d in losses.items() if s != "reference"}
        scores = {s: pts.mean(1) for s, pts in by.items()}
        points[mode] = scores
        stats[mode] = summary(scores)
        stats[mode]["channels"] = {
            s: dict(
                zip(channels, pts[0].reshape(-1, len(channels)).mean(0), strict=True)
            )
            for s, pts in by.items()
        }
    return points, stats


def summary(scores):
    return {
        "points": {s: v[0] for s, v in scores.items()},
        "joint_minus": {
            s: interval(scores["ridge"] - v) for s, v in scores.items() if s != "ridge"
        },
    }


def audit(folder, download=False):
    if sha256((HERE / "DRIFT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    packet, matrices, maps = load_maps()
    rows, _, _ = inputs(folder, download)
    rng = np.random.default_rng(293)
    panels = {}
    values = {}
    for k in PANELS:
        p = packet["panels"][k]
        n = len(p["channels"])
        h = p["steps"] * n
        v = vectors(rows[k], matrices[k])
        size = len(v)
        weights = np.vstack(
            [np.ones(size), rng.multinomial(size, np.full(size, 1 / size), DRAWS)]
        )
        a, b, c = masked_maps(np.array(p["moment"]), n)
        np.testing.assert_allclose(
            c, np.asarray(maps["ridge"][k])[h:, : h + 1], rtol=0, atol=1e-10
        )
        panels[k] = {}
        for name, sel in [("hidden", slice(h, None)), ("full", slice(h))]:
            err = {
                s: v @ np.asarray(maps[s][k])[sel].T
                for s in ("reference", "ridge", "local")
            }
            if name == "hidden":
                for slug, model in [("static", a), ("group", b)]:
                    err[slug] = v[:, : h + 1] @ model.T - v[:, h + 1 :]
            pts, panels[k][name] = compare(err, weights, p["channels"])
            for mode, res in pts.items():
                values.setdefault(name + "_" + mode, {})[k] = res
    summary_all = {
        key: {(k or "all"): summary(aggregate(rows, k)) for k in (None, *PANELS)}
        for key, rows in values.items()
    }
    passes = {
        cond: all(
            v["joint_minus"][control][1] > 0
            for key, outs in summary_all.items()
            if key.startswith(cond)
            for v in outs.values()
        )
        for cond, control in [("hidden", "group"), ("full", "local")]
    }
    return {"plan": PLAN, "passes": passes, "weighted": summary_all, "panels": panels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    text = (
        json.dumps(
            clean(audit(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "drift.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Drift results changed")
        print("Static, group drift and individual change comparisons match.")
    else:
        path.write_text(text)
