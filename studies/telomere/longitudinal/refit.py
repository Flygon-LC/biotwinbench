"""Exploratory comparison motivated by the original two-region results."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_followup import partition, select_transition
from studies.telomere.tissues.sources import verify

from .adults import BASE, FILES, PHYSICAL, TECH, frame, paired
from .evaluate import HERE, clean


def compare(a, b, edu):
    region = a.nicoya.to_numpy() == 1
    folds = np.full(len(a), -1)
    folds[~region] = partition(a.index[~region], "creles-outer/")
    errs = {
        key: np.full((len(a), 2), np.nan)
        for key in ("own", "pair", "technical", "plus_ts")
    }
    for j, k in enumerate(PHYSICAL[:2]):
        y = b[k].to_numpy()
        common = BASE + (["eduyear"] if edu else [])
        pair = common + PHYSICAL[:2]
        for key, cols in (
            ("own", common + [k]),
            ("pair", pair),
            ("technical", pair + TECH),
            ("plus_ts", pair + TECH + ["ts_num"]),
        ):
            x = a[cols].to_numpy()
            for f in range(-1, 5):
                train = (folds >= 0) & (folds != f)
                test = folds == f
                m = select_transition(x[train], y[train], a.index[train])
                errs[key][test, j] = (m.predict(x[test]) - y[test]) ** 2
    return {
        group: {
            desc: paired(errs[ref][keep], errs[linked][keep])
            for desc, ref, linked in (
                ("function", "own", "pair"),
                ("telomere", "technical", "plus_ts"),
            )
        }
        for group, keep in (("development", ~region), ("nicoya", region))
    }


def run(folder):
    a, b = frame(verify(folder, False, FILES) / "creles.dta")
    sel = a.dproxy == 0
    return clean(
        {
            "plan": hashlib.sha256((HERE / "REFIT.md").read_bytes()).hexdigest(),
            "pair": compare(a, b, False),
            "education": compare(a, b, True),
            "without_proxy_n": int(sel.sum()),
            "without_proxy": compare(a[sel], b[sel], True),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    r = run(args.directory)
    if args.check:
        if r != json.loads((HERE / "refit.json").read_text()):
            raise SystemExit("archive mismatch")
        print("Functional refit replay matches.")
    else:
        print(json.dumps(r, indent=2, allow_nan=False))
