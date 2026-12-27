"""Repeat spacing predictions and visibility checks using paired chromosome ends."""

import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_repeat import compare

from .sources import HERE

PLAN = "ef23901ba3432701933216faa10b0bc7620585cd939c4f924a2c6cae827d3d88"
PRIMARY = ["distance", "mean_offset", "tech_offset", "sensor_offset"]


def subsets(d):
    main = d["n"] >= 3
    tests = {
        "main": main,
        "strict": d["n"] >= 5,
        "exclude19": main & (d["chrom"] != 19),
        "visible": main & (d["visible"] >= 3),
        "medians": main & d["med"],
        "two_sided": main & (d["visible"] >= 3) & (d["target_visible"] >= 3),
    }
    return {k: {name: v[mask] for name, v in d.items()} for k, mask in tests.items()}


def run(raw, d):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    groups = subsets(d)
    a = groups["main"]
    out = {key: compare(v) for key, v in groups.items()}
    out["blocked"] = compare(a, block=True)
    out["ont"] = compare(a, "ont")
    out["assembly"] = compare(a, "assembly")
    ok = out["main"]["effects"]["gap"][1] > 0
    for k in PRIMARY:
        mean, low, _ = out["main"]["gain"][k]
        ok = (
            ok
            and mean >= 1
            and low > 0
            and all(
                out[key]["gain"][k][0] > 0 for key in ["blocked", "strict", "exclude19"]
            )
        )
    return {
        "plan": PLAN,
        "passed": bool(ok),
        "published": np.median(raw, axis=0).tolist(),
        "tests": out,
    }


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), 8)
    return o


def dump(value):
    return json.dumps(clean(value), sort_keys=True, indent=2, allow_nan=False) + "\n"
