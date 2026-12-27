"""Check the locked local comparison across three publications."""

import json
from hashlib import sha256

from biotwinbench.simulators import telomere_clone as model

from .sources import HERE, load

PLAN = "83c43b523f65fae3e6001d05ca16e2db7a001e7dcbb35a69028e9246cf5804a8"


def run(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    raw = load(folder, download)
    result = {"plan": PLAN, "passed": True, "beats_local": True}
    for kind in ["mean", "median"]:
        data = {k: model.contrasts(v, kind == "median") for k, v in raw.items()}
        a, da = model.source(data["transplant"])
        b, db = model.source(data["immune"])
        case = {}
        for label, rate, omitted in [
            ("transplant", b, db),
            ("immune", a, da),
            ("cml", (a + b) / 2, [(v + b) / 2 for v in da] + [(v + a) / 2 for v in db]),
        ]:
            rec = model.score(data[label], rate, omitted)
            rec["colonies"] = sum(len(y) for _, v in raw[label] for _, _, y, _ in v)
            case[label] = rec
            if label == "cml":
                continue
            for control in ["zero", "size", "label"]:
                z = rec[control]
                ok = z["gain"][0] > 0
                if kind == "mean":
                    ok = (
                        ok
                        and z["gain"][0] >= 2
                        and min(z["gain"][1], z["leave_test"][0], z["leave_source"][0])
                        > 0
                        and rec["shuffled_as_good"] / rec["shuffles"] < 0.025
                    )
                result["passed"] = bool(result["passed"] and ok)
            if kind == "mean":
                result["beats_local"] = bool(
                    result["beats_local"] and rec["local"]["gain"][1] > 0
                )
        result[kind] = case
    return result


def dump(value):
    def fmt(x):
        if isinstance(x, dict):
            return {k: fmt(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fmt(v) for v in x]
        return round(float(x), 9) if isinstance(x, float) else x

    return json.dumps(fmt(value), indent=2, allow_nan=False, sort_keys=True) + "\n"
