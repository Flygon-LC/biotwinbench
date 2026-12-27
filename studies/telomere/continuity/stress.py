"""Exploratory checks after the initial two-cohort comparison."""

import argparse
import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_continuity as m

from . import sources
from .replay import HERE, normalize

DESIGN = "6fb88986c7ec79f53146c6293710a5616b4f0fa4727047215cb64f7b33ae2212"


def functional(p):
    age, c, h, t, dx = p.age, p.cognition, p.stage, p.length, p.diagnosis
    x = np.column_stack([age, c[:, 0], h[:, 0]])
    y = c[:, 3] == 2
    ok = (dx != "control") & np.isfinite(x).all(1) & np.isfinite(t[:, 0])
    pd = ok & (dx == "PD")
    known = ok & np.isfinite(c[:, 3])
    train = dx[known] == "PD"
    follow5 = pd & np.isfinite(c[:, 5])
    u = np.column_stack([x, c[:, 1], h[:, 1]])
    mask = pd & known & np.isfinite(t[:, 1]) & np.isfinite(u).all(1) & (c[:, 1] < 2)
    interaction = np.column_stack(
        [
            x,
            (age - 70) ** 2,
            (age - 70) * c[:, 0],
            (age - 70) * (h[:, 0] - 2),
            c[:, 0] * (h[:, 0] - 2),
        ]
    )
    return {
        "change_labels": m.tipping(x[pd], t[pd, 0], p.event[pd], ~known[pd]),
        "refit_interactions": m.binary(interaction[pd], t[pd, 0], p.event[pd]),
        "shift": m.apply_elsewhere(x[known], t[known, 0], y[known], train, ~train),
        "five_year": m.binary(x[follow5], t[follow5, 0], c[follow5, 5] == 2),
        "landmarks": {
            key: m.binary(history[mask], marker[mask], y[mask])
            for key, history, marker in [
                ("baseline", x, t[:, 0]),
                ("updated_first", u, t[:, 0]),
                ("updated_second", u, t[:, 1]),
                ("updated_mean", u, t[:, :2].mean(1)),
                ("updated_both", u, t[:, :2]),
            ]
        },
    }


def build(root):
    if sha256((HERE / "STRESS.md").read_bytes()).hexdigest() != DESIGN:
        raise ValueError("Stress tests changed")
    p = sources.sweden(root)
    a, _ = sources.maternal(root)
    bee = sources.bee(root)
    twin, family = sources.twins(root)
    out = {"plan": DESIGN, "function": functional(p), "assays": {}}
    for name, data in [
        ("swedish", p.length[p.diagnosis == "PD", :3]),
        ("maternal", a),
        ("bee", bee),
        ("satsa", twin),
    ]:
        t = data[np.isfinite(data).all(1)]
        g = family if name == "satsa" else np.arange(len(t))
        out["assays"][name] = {**m.family_panel(t, g), "order": m.chronology(t, g)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = sources.verify(args.folder, args.fetch, sources.FILES | sources.EXTRA)
    output = (
        json.dumps(normalize(build(root)), allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    )
    if args.check:
        if output != (HERE / "stress.json").read_text():
            raise SystemExit("Stress results changed")
        print("Additional studies and sensitivity checks reproduced")
    else:
        print(output, end="")
