"""Human liver study. Decisions, diagnostics and cluster-level resampling."""

import argparse
import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_liver import Holdout, NoComparisons

from .sources import load

HERE = Path(__file__).parent
PLAN = "ebdb427df2e5ec062be36593e7bdc83d3a2f506578e25c9f3e32777509a02bf0"
LINK = "linked vs clinical"
JOINT = "joint vs tumor"


def gains(metrics):
    return {
        k + " vs " + j: 100 * (1 - metrics[k]["error"] / metrics[j]["error"])
        for k, names in {
            "linked": ("clinical", "flat", "binary", "continuous"),
            "joint": ("clinical", "tumor", "nearby"),
            "product": ("joint",),
            "clinical": ("flat",),
            "external": ("flat",),
            "continuous": ("clinical",),
            "binary": ("clinical",),
            "tumor": ("clinical",),
            "nearby": ("clinical",),
        }.items()
        if k in metrics
        for j in names
        if j in metrics
    } | {
        k + " vs clinical": 100
        * (1 - metrics[k]["error"] / metrics["clinical"]["error"])
        for k in ("weak", "strong", "parity", "median", "literal", "reverse")
        if k in metrics
    }


def summary(h, **kwargs):
    scores = h.evaluate(**kwargs)
    return {
        "people": len(h.a.time),
        "plates": len(h.groups),
        "pairs": len(h.i),
        "contributing_plates": len(set(h.g)),
        "distinct_earlier_deaths": len(np.unique(h.i)),
        "metrics": scores,
        "gains": gains(scores),
    }


def bootstrap(h):
    rng = np.random.default_rng(6204)
    n = len(h.groups)
    res = []
    for count in rng.multinomial(n, np.full(n, 1 / n), size=2000):
        try:
            res.append(gains(h.evaluate(copies=count)))
        except NoComparisons:
            continue
    if len(res) < 1900:
        raise ValueError("Insufficient valid resamples")
    return len(res), {
        k: np.quantile([x[k] for x in res], [0.025, 0.975]).tolist() for k in res[0]
    }


def rearrange(a):
    rng = np.random.default_rng(466)
    ref = gains(Holdout(a.recompute()).evaluate(short=True))
    values = [gains(Holdout(a.permute(rng)).evaluate(short=True)) for _ in range(999)]
    return {
        k: (1 + sum(x[k] >= ref[k] - 1e-10 for x in values)) / 1000
        for k in (LINK, JOINT)
    }


def analysis(data):
    a = data.select(data.time > 6)
    h = Holdout(a)
    result = summary(h, detailed=True)
    result["cutoff_exceeded"] = int(np.sum(a.ratio > 3.97))
    result["mismatches"] = int(np.sum(abs(np.log(a.ratio) - a.tumor + a.nearby) > 1e-4))
    valids, bounds = bootstrap(h)
    result.update(draws=valids, bounds=bounds)
    tail = result["tail"] = rearrange(a)
    x = a.clinical
    richer = replace(
        a, clinical=np.c_[x, x[:, 0] ** 2, x[:, 4] ** 2, x[:, 0] * x[:, 4]]
    )
    keep = abs(np.log(a.ratio) - a.tumor + a.nearby) <= 1e-4
    alt = {
        "low": summary(h, penalty=0.01),
        "high": summary(h, penalty=1),
        "flex": summary(Holdout(richer)),
        "reconstructed": summary(Holdout(a.recompute())),
        "omit": summary(Holdout(a.select(keep))),
        "all": summary(Holdout(a, across=True)),
    }
    alt.update(
        {
            "entry " + str(m): summary(
                Holdout(data.select(data.time > m)), detailed=True
            )
            for m in (0, 3, 12)
        }
    )
    alt.update({"end " + str(m): summary(Holdout(a, m)) for m in (36, np.inf)})
    result["sensitivity"] = alt
    drop = [gains(h.evaluate(copies=(h.groups != g).astype(int))) for g in h.groups]
    result["omissions"] = {
        k: [min(d[k] for d in drop), max(d[k] for d in drop)] for k in drop[0]
    }
    joint = (
        all(bounds["joint vs " + k][0] > 0 for k in ["clinical", "tumor", "nearby"])
        and tail[JOINT] < 0.025
    )
    result["met"] = {
        "transfer": bool(
            result["gains"][LINK] > 5
            and all(
                bounds["linked vs " + k][0] > 0
                for k in ("clinical", "flat", "binary", "continuous")
            )
            and result["metrics"]["linked"]["ordering"]
            > result["metrics"]["clinical"]["ordering"]
            and all(
                alt[k]["gains"][LINK] > 0
                for k in ("low", "high", "flex", "reconstructed", "omit", "all")
            )
            and result["omissions"][LINK][0] > 0
            and tail[LINK] < 0.025
        ),
        "joint": bool(joint),
        "product": bool(joint and bounds["product vs joint"][0] > 0),
    }
    return {"plan": PLAN, **result}


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return round(float(o), 8) if isinstance(o, (float, np.floating)) else o


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    d = analysis(load(args.folder, args.download))
    content = json.dumps(clean(d), allow_nan=False, indent=2) + "\n"
    output = HERE / "results.json"
    if args.check:
        if output.read_text() != content:
            raise ValueError("Results changed")
        print("Liver study, refits and controls reproduced.")
    else:
        output.write_text(content)
