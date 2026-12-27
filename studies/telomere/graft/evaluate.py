"""Retrospective check of donor linkage across studies."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_graft import predict
from studies.telomere.recovery.evaluate import clean

from .sources import load

HERE = Path(__file__).resolve().parent
PLAN = "c10dd31118c661317554ac18d1ec9dc64584cf53375ddb735eb2eeda22b3d712"
LINKS = [
    ("age", "displacement"),
    ("age2", "displacement"),
    ("age", "match"),
    ("age2", "match2"),
    ("neighbor", "displacement"),
]
SUPERIOR = [
    (k, "displacement") for k in ["regression", "gap", "all", "all2", "match", "match2"]
]
SPECIFIC = [("shared", "displacement"), ("total", "both"), ("total2", "both2")]


def compare(losses, draws, pairs):
    out = {}
    for a, b in pairs:
        old, new = losses[a], losses[b]
        delta = 100 * (1 - (draws @ new) / (draws @ old))
        omit = 100 * (1 - (new.sum() - new) / (old.sum() - old))
        out[b + "_over_" + a] = {
            "gain": 100 * (1 - new.mean() / old.mean()),
            "interval": np.percentile(delta, [2.5, 97.5]).tolist(),
            "wins": int((new < old).sum()),
            "worst_omit": omit.min(),
        }
    return out


def score(panel, across=False):
    split = panel[0][:, 2] > np.median(panel[0][:, 2]) if across else None
    errors, alt = predict(*panel, split)

    def report(mask):
        n = int(mask.sum())
        draws = np.random.default_rng(51814).multinomial(
            n, np.full(n, 1 / n), size=10000
        )
        out = {"n": n}
        for key, cols in [("lymphocytes", slice(0, 1)), ("subsets", slice(1, 5))]:
            loss = {name: (e[mask, cols] ** 2).mean(1) for name, e in errors.items()}
            loss["neighbor"] = alt[mask, cols].mean(1)
            pairs = (
                LINKS + SUPERIOR + [("same", "displacement"), ("mean", "displacement")]
            )
            if key == "subsets":
                pairs += SPECIFIC
            out[key] = {
                "rmse": {k: np.sqrt(v.mean()) for k, v in loss.items()},
                "bias": {k: e[mask, cols].mean() for k, e in errors.items()},
                "tests": compare(loss, draws, pairs),
            }
        out["cell_rmse"] = {
            k: np.sqrt(np.mean(v[mask] ** 2, axis=0)).tolist()
            for k, v in errors.items()
        }
        return out

    if across:
        return {"shorter": report(~split), "longer": report(split)}
    return report(np.ones(len(alt), bool))


def gate(full, others, key, pairs, min_gain=0):
    def test(result, k):
        return result[key]["tests"][k]

    for a, b in pairs:
        k = b + "_over_" + a
        main = test(full, k)
        if main["gain"] < min_gain or main["interval"][0] <= 0:
            return False
        if any(test(o, k)["gain"] <= 0 for o in others):
            return False
    return True


def study(source):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    panel, repeat, flags = source
    diff = panel[1] - panel[2]
    main = score(panel)
    reduced = score(tuple(x[~flags.any(1)] for x in panel))
    substitute = score((*panel[:2], repeat, *panel[3:]))
    periods = score(panel, True)
    others = [reduced, substitute, *periods.values()]
    link = gate(main, others, "lymphocytes", LINKS, 10)
    return {
        "plan": PLAN,
        "discrepancies": flags.sum(0).tolist(),
        "mean_gap": diff.mean(0).tolist(),
        "sd_gap": diff.std(0, ddof=1).tolist(),
        "median_years": np.median(panel[0][:, 2]),
        "full": main,
        "reduced": reduced,
        "alternate": substitute,
        **periods,
        "donor_signal": link,
        "specific": gate(main, others, "subsets", SPECIFIC),
        "superior": link and gate(main, others, "lymphocytes", SUPERIOR),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = (
        json.dumps(
            clean(study(load(args.folder, args.download))), indent=2, allow_nan=False
        )
        + "\n"
    )
    out = HERE / "results.json"
    if args.check:
        if out.read_text() != result:
            raise SystemExit("Long-term donor analysis mismatch")
        print("Long-term donor analysis matches.")
    else:
        out.write_text(result)
