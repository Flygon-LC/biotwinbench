"""Calculate grouped squared errors and test specificity of the arm assignment."""

import json
from hashlib import sha256

from biotwinbench.simulators import telomere_breaks as model

from .sources import HERE, KINDS, load

PLAN = "d905c7d6288fcf9b17ec2fc544d29044221d234d8dd6d3652bbfbd18e2670170"


def run(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    raw = load(folder, download)
    out = {"plan": PLAN, "passed": True, "tests": {}}
    for mode in ["main", "all", "present"]:
        data = model.prepare(*raw, mode)
        z = out["tests"][mode] = {"pairs": len(data[0]), "samples": len(set(data[0]))}
        for conditional, tag in enumerate(["baseline", "conditional"]):
            z[tag] = dict(
                zip(["all", *KINDS], model.summarize(data, conditional), strict=True)
            )
            r = z[tag]["all"]
            ok = r["reduction"][0] > 0
            if mode == "main":
                ok = (
                    ok
                    and r["reduction"][0] >= 2
                    and min(r["reduction"][1], r["omit"][0], r["vs_swap"], r["vs_zero"])
                    > 0
                    and r["shuffled_at_least_as_good"] / r["shuffles"] < 0.025
                )
            out["passed"] = bool(out["passed"] and ok)
    return out


def dump(value):
    def fmt(x):
        if isinstance(x, dict):
            return {k: fmt(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fmt(v) for v in x]
        return round(float(x), 9) if isinstance(x, float) else x

    return json.dumps(fmt(value), indent=2, allow_nan=False, sort_keys=True) + "\n"
