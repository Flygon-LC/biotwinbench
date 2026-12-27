"""Reproduce contrasts from the original public sources. Never write individual rows."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_plasma as m

from . import exposure, lawal, sources, tables

HERE = Path(__file__).resolve().parent
PLANS = {
    "TIES.md": "6cfc3df9e841540d4aa83ae9a755ec45563617d88bcf46168ca4b096767c9423",
    "BOUNDS.md": "4fd02c496d2759e2290a3b50bb46abf31154f47eeaa5cc6f8a4350f1b18f2567",
    "FAMILIES.md": "c6c44a4bc163177d943bafb89880b7e11021ce7a1728d23c108be67d7cfb6f6d",
    "OFFSET.md": "f29a32db20a21c4ccf3437639d465a6409edec7f66d916953a34e13c776625b5",
    "PLAN.md": "154ebc93972013fbffc3ad957f34660a083884229a3c9f21d03643b6a9c5eb60",
    "SHIFT.md": "40ea2d7f73ea70b2a7f161d5eaec7254eb03bb6ed84fc90bb8e47ffdfe3073b7",
    "BELGIUM.md": "6d821ea3039b793382858ff9925889add35fdea58fc33030c53c39eaa10f6a0a",
}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float):
        if not np.isfinite(x):
            raise ValueError("Nonfinite output")
        return float(f"{x:.8g}")
    return x


def col(rows, key):
    return np.array([r[key] for r in rows], float)


def mapping(rows, child, key, seed, control=False):
    case = [
        r for r in rows if r[key] is not None and (child or r["menopause"] is not None)
    ]
    groups = np.array([r["gene"] or "control" for r in case])
    y = col(case, key)
    age = np.log(col(case, "age"))
    features = [age]
    features.extend(
        col(case, name)
        for name in (["male"] if child else ["bmi", "smoke", "menopause"])
    )
    if len(np.unique(groups)) > 1:
        features.extend((groups == g).astype(float) for g in np.unique(groups))
    x = np.column_stack(features)
    raw = col(case, "gran" if control else "plasma")
    d = raw if control else np.log(raw)
    primary = m.check(x, y, d, groups, seed, child)

    def get(a, cue=d, k=1.0):
        base, plus, _ = m.errors(a, y, cue[None], np.ones((1, len(y))), k)[0]
        return m.ratio(base, plus).item()

    other = {
        "age": get(x[:, :1]),
        "mean": get(x[:, :0]),
        "raw": get(x, raw),
        "penalty_0.1": get(x, k=0.1),
        "penalty_10": get(x, k=10.0),
    }
    if child and not control and key == "tl":
        other["granulocytes_on_both_sides"] = get(
            np.column_stack([x, col(case, "gran")])
        )
    return primary | {"sensitivity_gain": other}


def bounds(root, lineage, targets):
    ref = sources.reference(root)
    a = {
        k: m.envelope(ref, t, g, 87172 + i)
        for i, (k, (t, g)) in enumerate(targets.items())
    }
    a["dc"] = m.envelope(ref, lineage, np.arange(len(lineage)), 97172)
    for train in ref.values():
        train[:, 1] = 0
    for i, (k, t, limit) in enumerate(
        [("belgium", sources.belgium(root), None), ("sande", sources.sande(root), 20)]
    ):
        a[k] = m.envelope(ref, t, np.arange(len(t)), 107172 + i, limit)
    a["equal_age"] = {
        k: m.equal_age(ref, t, 147172 + i)
        for i, (k, t) in enumerate(
            [("sande", sources.sande(root)), ("belgium", sources.belgium(root))]
        )
    }
    a["differences"] = {
        k: m.differences(ref, t, 127172 + i, limit)
        for i, (k, t, limit) in enumerate(
            [
                ("sande", sources.sande(root), 20),
                ("unique_age", sources.sande(root, True), None),
                ("belgium", sources.belgium(root), None),
            ]
        )
    }
    return a


def build(root):
    for name, digest in PLANS.items():
        if sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Analysis plan changed")
    data = tables.load(root)
    dc = data["dc"]
    rows = dc + data["marrow"]
    group = m.contrast(
        np.column_stack([np.log(col(rows, "age")), col(rows, "male")]),
        np.log(col(rows, "plasma")),
        len(dc),
    )
    primary = {
        k: mapping(data[k], k == "dc", "tl", 7172 + i)
        for i, k in enumerate(["dc", "carriers", "controls"])
    }
    secondary = {
        k: mapping(dc, True, k, 17172 + i)
        for i, k in enumerate(["gran", "bcell", "naive"])
    }
    paired = mapping(dc, True, "tl", 37172, True)
    lineage = sources.validate(
        [[r["age"], 1 - r["male"], r["gran"], r["tl"]] for r in dc], 12
    )
    labels = np.array([r["gene"] for r in dc])
    bc = sources.belgium(root)
    be, transport = {}, {}
    target_sets = {
        key: lawal.lawal(root, earliest, grouping)
        for key, earliest, grouping in [
            ("merged", False, "merged"),
            ("prefix", False, "prefix"),
            ("earliest", True, "merged"),
        ]
    }
    offsets = {}
    for i, (name, a) in enumerate(sources.reference(root).items()):
        transport[name] = m.shift_check(a, lineage, labels, 47172 + i)
        transport[name + "_under18"] = m.shift_check(
            a[a[:, 0] < 18], lineage, labels, 57172 + i
        )
        offsets[name] = {
            k: m.family_check(a, t, gr, 77172 + i + 2 * j)
            for j, (k, (t, gr)) in enumerate(target_sets.items())
        }
        transport[name]["calibrated"] = m.recalibrated(a, lineage)
        a = a.copy()
        a[:, 1] = 0
        be[name] = m.shift_check(a, bc, None, 67172 + i)
        be[name]["calibrated"] = m.recalibrated(a, bc)
    return clean(
        {
            "offsets": offsets,
            "bounds": bounds(root, lineage, target_sets),
            "plans": PLANS,
            "group": group,
            "primary": primary,
            "secondary": secondary,
            "paired": paired,
            "plasma_pass": all(r["passed"] for r in primary.values()),
            "children": transport,
            "belgium": be,
            "exposure": exposure.run(root),
        }
    )


def verify(folder, fetch=False, write=False):
    report = build(sources.verify(folder, fetch))
    path = HERE / "results.json"
    if write:
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    if report != json.loads(path.read_text()):
        raise ValueError("Result mismatch")
    print("Plasma", report["plasma_pass"])
    for name, row in report["belgium"].items():
        print(name, "measurement", row["measurement"], "equation", row["equation"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    verify(args.folder, args.fetch, args.write)
