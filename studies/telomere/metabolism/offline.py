"""Recompute the archived forecast comparisons without network access or participant data."""

import json

import numpy as np

from .archive import HERE, audit, clean, load_maps
from .drift import masked_maps
from .paired import aggregate


def verify_points():
    if clean(audit()) != json.loads((HERE / "archive.json").read_text()):
        raise ValueError("Archive mismatch")
    packet, matrices, maps = load_maps()
    drift = json.loads((HERE / "drift.json").read_text())
    paired = json.loads((HERE / "paired.json").read_text())
    entrants = [k for k in maps if k not in ("local", "ridge", "reference", "trend")]
    for hidden in [True, False]:
        cond = "hidden" if hidden else "full"
        for centered in [False, True]:
            mode = "centered" if centered else "observed"
            panels = {}
            for k, m in matrices.items():
                if k not in packet["panels"]:
                    continue
                p = packet["panels"][k]
                h = p["steps"] * len(p["channels"])
                rows = {
                    s: np.array(maps[s][k])[h * hidden : h * (1 + hidden)]
                    for s in ["local", "reference", "ridge"] + entrants
                }
                if hidden:
                    a, b, c = masked_maps(np.asarray(p["moment"]), len(p["channels"]))
                    np.testing.assert_allclose(
                        c, rows["ridge"][:, : 1 + h], rtol=0, atol=1e-10
                    )
                    rows.update(static=np.c_[a, -np.eye(h)], group=np.c_[b, -np.eye(h)])
                metric = m - np.outer(m[0], m[0]) if centered else m
                losses = {s: (r @ metric * r).sum(1) for s, r in rows.items()}
                ref = losses.pop("reference")
                panels[k] = {
                    s: np.mean(100 * ref / (ref + x)) for s, x in losses.items()
                }
                for name, value in drift["panels"][k][cond][mode]["points"].items():
                    np.testing.assert_allclose(
                        panels[k][name], value, rtol=0, atol=1e-6
                    )
            for omit, comparison in drift["weighted"][cond + "_" + mode].items():
                combined = aggregate(panels, None if omit == "all" else omit)
                check = comparison["points"].copy()
                if hidden and not centered:
                    other = paired["all"] if omit == "all" else paired["omit"][omit]
                    check.update({s: other["scores"][s] for s in entrants})
                for name, value in check.items():
                    np.testing.assert_allclose(combined[name], value, rtol=0, atol=1e-6)
    print(
        "Original scores and audit point estimates match. Intervals require the separate participant replay."
    )


if __name__ == "__main__":
    verify_points()
