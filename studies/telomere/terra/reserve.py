"""Independent people from smaller and nonprimary sample groups in the same resource."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_junctions import project
from biotwinbench.simulators.telomere_terra import split

from .evaluate import delta, take, tidy
from .sources import load

HERE = Path(__file__).parent
NAMES = ["breaks", "breaksFull", "lean", "leanDNA", "leanFull", "base", "baseFull"]
PAIRS = {
    "panel": ("leanFull", "lean"),
    "breaks": ("leanFull", "breaks"),
    "minimal": ("leanFull", "breaksFull"),
    "DNA": ("leanDNA", "lean"),
    "patterns": ("leanFull", "leanDNA"),
    "simple": ("breaksFull", "breaks"),
    "signatures": ("baseFull", "base"),
    "trees": ("treeFull", "tree"),
}


def report(t, p):
    y = (t["events"] > 0).astype(float)
    errors = {k: (v - y) ** 2 for k, v in p.items()}
    strata = split(t["side"])
    values = {k: np.mean([v[i].mean() for i in strata]) for k, v in errors.items()}
    return {
        "n": len(y),
        "mse": values,
        "effects": {k: delta(values[a], values[b]) for k, (a, b) in PAIRS.items()},
    }


def at(d, p, idx):
    return report(take(d, idx), {k: v[idx] for k, v in p.items()})


def run(s, t):
    p = project(s, t, NAMES)
    p.update(
        {
            "tree" + k[4:]: v
            for k, v in project(
                s, t, ["lean", "leanDNA", "leanFull"], model="boost"
            ).items()
        }
    )
    rng = np.random.default_rng(98)

    def sample(groups):
        return np.concatenate([rng.choice(i, len(i)) for i in groups])

    def intervals(rows):
        return {
            k: list(np.percentile([r[k] for r in rows], [2.5, 97.5])) for k in PAIRS
        }

    a = split(s["g"])
    b = [
        [
            np.flatnonzero((t["g"] == g) & (t["side"] == k))
            for g in np.unique(t["g"][t["side"] == k])
        ]
        for k in [0, 1]
    ]
    by_person = []
    by_project = []
    for _ in range(1000):
        idx = sample(b[0] + b[1])
        dest = take(t, idx)
        refit = project(take(s, sample(a)), dest, NAMES)
        refit.update({k: p[k][idx] for k in ["tree", "treeFull"]})
        by_person.append(report(dest, refit)["effects"])
        j = np.concatenate(
            [
                groups[h]
                for groups in b
                for h in rng.integers(len(groups), size=len(groups))
            ]
        )
        by_project.append(at(t, p, j)["effects"])
    return tidy(
        {
            "plan": sha256((HERE / "RESERVE.md").read_bytes()).hexdigest(),
            "training": len(s["g"]),
            "all": report(t, p),
            "primary": at(t, p, t["side"] == 0),
            "secondary": at(t, p, t["side"] == 1),
            "nonprimaryProjects": {
                g: at(t, p, (t["g"] == g) & (t["side"] == 1))
                for g in ["MELA-AU", "SKCM-US"]
            },
            "leaveOut": {
                g: at(t, p, t["g"] != g)["effects"]["panel"] for g in np.unique(t["g"])
            },
            "interval": intervals(by_person),
            "byProject": intervals(by_project),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "reserve.json"
    text = (
        json.dumps(
            run(
                load(args.folder, junctions=True),
                load(args.folder, junctions=True, reserve=True),
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    if args.check:
        if text != path.read_text():
            raise SystemExit("reserve results differ")
        print("Matched reserve study.")
    else:
        path.write_text(text)
