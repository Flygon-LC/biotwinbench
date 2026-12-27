"""Cross-assay and time-ordered external validation. Export aggregate scores only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from .sources import load

HERE = Path(__file__).parent
PLAN = "3a43f9ba1521ea93123806f2cd5ba55507f3adf3f09cfe8ed441bd8b682fb83b"


def prepare(a, endpoint, years, mode):
    if mode == "typed":
        a = a[a[:, 6] == 0]
    elif mode == "tert":
        a = a[a[:, 10] == 1]
    elif mode == "primary":
        a = a[a[:, 11] == 1]
    q = sim.percentiles(a[:, 7])
    features = np.column_stack((a[:, :7], a[:, 9], q, q * q))
    if endpoint == "assay":
        y, w = a[:, 8], np.ones(len(a))
    else:
        if endpoint not in ("death", "first"):
            raise ValueError("Unknown outcome")
        features = np.c_[features, a[:, 8], a[:, 8] * q]
        index = 12 if endpoint == "death" else 14
        y, w = sim.horizon(a[:, index], a[:, index + 1], years, mode == "weighted")
    keep = w > 0
    return features[keep], y[keep], w[keep]


def run_pair(
    data, endpoint, years=5, mode="main", penalty=0.05, detail=False, testonly=None
):
    (x, y, w), (z, u, v) = [prepare(a, endpoint, years, mode) for a in data]
    if testonly:
        use = {
            "high": z[:, 3] == 1,
            "normal": (z[:, 5] + z[:, 6]) == 0,
            "no_known": z[:, 5] == 0,
            "no_amp": z[:, 4] == 0,
        }[testonly]
        z, u, v = z[use], u[use], v[use]
    assay = endpoint == "assay"
    base = list(range(8 if mode == "tert" else 7))
    linked = base + ([8, 9] if assay else [8, 9, 10])
    sets = {"base": base, "linked": linked}
    if detail:
        if assay:
            sets.update(
                clinical=base[:5], length=[8, 9], clinical_length=base[:5] + [8, 9]
            )
        else:
            sets.update(
                length=base + [8, 9], circle=base + [10], interaction=linked + [11]
            )
    stats = {}
    predictions = {}
    penalties = {}
    for key, cols in sets.items():
        xx = x[:, cols]
        lam = sim.tune(xx, y, w) if penalty is None else penalty
        model = sim.fit(xx, y, w, lam)
        penalties[key] = lam
        p = predictions[key] = model.probability(z[:, cols])
        stats[key] = sim.measure(u, v, p)
        if key == "linked" and detail:
            null = sim.reassign(
                model, z[:, cols], len(base), 4 * z[:, 4] + 2 * z[:, 5] + z[:, 3], u, v
            )
    out = {
        "train": len(x),
        "test": len(z),
        "comparison": sim.paired(u, v, predictions["base"], predictions["linked"]),
        "scores": stats,
        "penalties": penalties,
    }
    if detail:
        out["shuffle"] = null
        out["event_rate"] = np.average(u, weights=v)
        pairs = (
            [
                ("clinical", "clinical_length"),
                ("clinical", "linked"),
                ("length", "linked"),
            ]
            if assay
            else [
                ("base", "length"),
                ("base", "circle"),
                ("circle", "linked"),
                ("length", "linked"),
                ("linked", "interaction"),
            ]
        )
        out["extra"] = {
            b + " vs " + a: sim.paired(u, v, predictions[a], predictions[b])
            for a, b in pairs
        }
    return out


def run(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data = load(folder, download)
    result = {"plan": PLAN}
    for endpoint, years in [
        ("assay", 0),
        ("death", 5),
        ("first", 5),
        ("death", 3),
        ("first", 3),
    ]:

        def call(*, endpoint=endpoint, years=years, reverse=False, **kwargs):
            return run_pair(data[::-1] if reverse else data, endpoint, years, **kwargs)

        records = {
            "main": call(detail=True),
            "reverse": call(reverse=True, detail=True),
            "primary": call(mode="primary"),
            "tert": call(mode="tert"),
            "tuned": call(penalty=None),
            "light": call(penalty=0.005),
            "heavy": call(penalty=0.5),
        }
        if endpoint == "assay":
            records.update(
                {k: call(testonly=k) for k in ("normal", "no_known", "no_amp")}
            )
            records["typed"] = call(mode="typed")
        else:
            records.update(weighted=call(mode="weighted"), high=call(testonly="high"))
        r = records["main"]
        check = [
            "reverse",
            "tuned",
            "light",
            "heavy",
            "normal" if endpoint == "assay" else "weighted",
        ]
        records["met"] = bool(
            r["comparison"]["gain"] > (10 if endpoint == "assay" else 5)
            and r["comparison"]["range"][0] > 0
            and r["scores"]["linked"]["auc"] > r["scores"]["base"]["auc"]
            and r["shuffle"]["tail"] < 0.025
            and min(records[k]["comparison"]["gain"] for k in check) > 0
        )
        result[endpoint + str(years)] = records
    return result


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 8)
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    target = HERE / "results.json"
    if args.check:
        if content != target.read_text():
            raise SystemExit("Results changed")
        print("External marker and later outcome checks reproduced.")
    else:
        target.write_text(content)
