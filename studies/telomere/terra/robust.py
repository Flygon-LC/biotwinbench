"""Post-scoring checks on the direction of transfer for TERRA."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_terra import fit

from .evaluate import basic, errors, take, tidy
from .sources import load


def run(d):
    project = np.array([v.split("/")[0] for v in d["g"]])
    out = {}
    for a in [0, 1]:
        left = d["side"] == a
        right = d["side"] == 1 - a
        train = take(d, left)
        test = take(d, right)
        m = fit(train, train["rna"], "both")
        ratio = fit(train, train["rna"], "ratio")
        out[str(a)] = {
            "log2_dna_slopes": list((m.estimator / m.scale)[-2:]),
            "ratio_slope": (ratio.estimator / ratio.scale)[0],
            "drop_train": {
                p: basic(take(d, left & (project != p)), test)
                for p in np.unique(project[left])
            },
            "drop_test": {
                p: basic(train, take(d, right & (project != p)))
                for p in np.unique(project[right])
            },
        }
    # Project-exclusive prediction, preserving related tumors together.
    cluster = np.array(
        [
            {
                "KIRC": "renal",
                "KIRP": "renal",
                "KICH": "renal",
                "COAD": "bowel",
                "READ": "bowel",
                "LUAD": "lung",
                "LUSC": "lung",
                "LGG": "brain",
                "GBM": "brain",
            }.get(v.split("-")[0], v)
            for v in project
        ]
    )
    rows = {}
    for k in np.unique(cluster[d["side"] != 2]):
        t = take(d, cluster == k)
        e = errors(
            take(d, (cluster != k) & (d["side"] != 2)), t, ["context", "both", "ratio"]
        )
        for g in np.unique(t["g"]):
            rows[g] = {j: v[t["g"] == g].mean() for j, v in e.items()}
    out["held_out"] = rows
    out["loss"] = {
        j: np.mean([v[j] for v in rows.values()]) for j in next(iter(rows.values()))
    }
    return tidy(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = Path(__file__).with_name("robust.json")
    text = json.dumps(run(load(args.folder)), allow_nan=False, indent=2) + "\n"
    if args.check:
        if text != path.read_text():
            raise SystemExit("sensitivity differs")
        print("Sensitivity matched.")
    else:
        path.write_text(text)
