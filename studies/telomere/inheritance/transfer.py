"""A second family and six-family stress checks using published blood summaries."""

import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from biotwinbench.simulators.telomere_inheritance import EndModel

from .evaluate import HERE, clean, score
from .sources import load, sheet, verify

SOURCE = {
    "arm-source.zip": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC13642928.1/41467_2026_77310_MOESM4_ESM.zip",
        "2d5596abab1fa513e9689efce901cc76230de970c25bc405b4eaa8f8984bb9d2",
    )
}
PLAN = "3972b13136ac8a1960494a3c04640480e91f3b0debd948d1f68047eeb446e532"


def family_tables(folder, download=False):
    folder = verify(folder, download, SOURCE)
    with ZipFile(folder / "arm-source.zip") as z:
        content = z.read("Source Data 3.xlsx")
    groups = defaultdict(list)
    for title, role in zip(
        ("Fig.3A", "Fig.3B and Fig.S2", "Fig.3C and Fig.S3"),
        ("Daughter", "Father", "Mother"),
    ):
        rows = sheet(io.BytesIO(content), title)
        if (
            rows[0][2] != "Median telomere length (bp)"
            or rows[0][4] != "Median TVS abundance (bp)"
        ):
            raise ValueError("Family 1 schema")
        for arm, depth, y, _, v in rows[1:]:
            groups[1, role].append((arm, depth, y, v))
    rows = sheet(io.BytesIO(content), "Fig.S15")
    if rows[0][1] != "Telomere cluster ID" or rows[0][4] != "Median TVS abundance (bp)":
        raise ValueError("Other family schema")
    for label, _, depth, y, v in rows[1:]:
        family, role = label.split("-")
        groups[int(family.removeprefix("Family")), role].append((None, depth, y, v))
    if len(groups) != 19 or any(
        not (depth > 0 and y > 0 and v >= 0)
        for g in groups.values()
        for _, depth, y, v in g
    ):
        raise ValueError("Unexpected family data")
    return groups


def family_arms(model, groups, exact=False, depth=False, source="both"):
    arms = defaultdict(lambda: defaultdict(list))
    for role in ("Mother", "Father", "Daughter"):
        for a, n, y, _ in groups[1, role]:
            if re.fullmatch("chr[0-9]+[pq]", a):
                arms[a][role].append([n, y])
    rows = []
    for a, vals in sorted(arms.items()):
        if len(vals) != 3 or (exact and any(len(x) != 2 for x in vals.values())):
            continue
        n = int(a[3:-1])
        (nm, m), (nf, f), (nc, c) = [
            np.mean(vals[role], axis=0) for role in ("Mother", "Father", "Daughter")
        ]
        am, bm = model.means[a, "mother"]
        af, bf = model.means[a, "father"]
        link = (model.step(a, "mother", m) + model.step(a, "father", f)) / 2
        dev = {"both": (m - am + f - af) / 2, "mother": m - am, "father": f - af}[
            source
        ]
        base = (bm + bf) / 2
        if source != "both":
            link = base + model.slope * dev
        row = [c, n, float(a.endswith("q")), dev, link, base, (am + af) / 2, am, af]
        if depth:
            row.extend(np.log([nm, nf, nc]))
        rows.append(row)
    y, chrom, q, deviation, linked, base, *other = np.asarray(rows).T
    features = np.column_stack([base, q, *other])
    return score(
        features,
        y,
        chrom,
        q,
        deviation,
        {"arm": base, "linked": linked, "unit": base + deviation},
    )


def prepare(groups, threshold, subtract):
    people = []
    for (family, _), rows in groups.items():
        eligible = [r for r in rows if r[1] > threshold]
        if len(eligible) < 2:
            raise ValueError("Insufficient within-person data")
        arm, n, y, v = zip(*eligible)
        y = np.array(y) - subtract * np.array(v)
        columns = np.column_stack([np.log(n), np.log(n) ** 2, np.array(v) / 1000])
        x = columns - columns.mean(0)
        people.append((family, arm, x, y - y.mean()))
    return people


def variants(groups, threshold=20, subtract=1):
    people = prepare(groups, threshold, subtract)
    size = Counter(f for f, _, _, _ in people)
    records = []
    labels = ["depth", "linear", "quadratic", "shuffle"]
    rng = np.random.default_rng(781261)
    for family in range(1, 7):
        train = [(x, y, 1 / (size[g] * len(y))) for g, _, x, y in people if g != family]

        def design(x):
            z = np.column_stack([x, x[:, 2] ** 2, x[:, 0] * x[:, 2]])
            return z - z.mean(0)

        weights = []
        for k in [2, 3, 5]:
            xx = np.vstack([design(x)[:, :k] * np.sqrt(w) for x, _, w in train])
            yy = np.concatenate([y * np.sqrt(w) for _, y, w in train])
            weights.append(np.linalg.lstsq(xx, yy, rcond=None)[0])
        person_losses = []
        arm_losses = []
        for g, arm, x, y in people:
            if g != family:
                continue
            errors = np.column_stack([design(x)[:, : len(w)] @ w - y for w in weights])
            losses = np.mean(errors**2, axis=0)
            # Replace the centered variant input by an independent uniform
            # permutation of the same person's values, in the fitted linear model.
            predicted = design(x)[:, :2] @ weights[1][:2]
            extra = x[:, 2] * weights[1][2]
            shuffle = np.mean((predicted - y) ** 2) + np.mean(extra**2)
            person_losses.append(np.r_[losses, shuffle])
            if family == 1:
                diffs = []
                for a, m in Counter(arm).items():
                    if m == 2 and re.fullmatch("chr[0-9]+[pq]", a):
                        e = errors[np.array(arm) == a]
                        diffs.append(((e[0] - e[1]) / 2) ** 2)
                arm_losses.append((len(diffs), np.mean(diffs, axis=0)))
        records.append(np.mean(person_losses, axis=0))
        if family == 1:
            count = sum(n for n, _ in arm_losses)
            paired = np.mean([l for _, l in arm_losses], axis=0)
    losses = np.array(records)
    gains = 100 * (1 - losses[:, 1] / losses[:, 0])
    # Entire families are resampled with equal probability and weight.
    draws = rng.multinomial(6, [1 / 6] * 6, size=5000)
    ci = np.percentile(
        100 * (1 - draws @ losses[:, 1] / (draws @ losses[:, 0])), [2.5, 97.5]
    )

    def summary(m):
        return {name: float(100 * (1 - v / m[0])) for name, v in zip(labels[1:], m[1:])}

    return {
        "ends": sum(len(y) for *_, y in people),
        "people": len(people),
        "families": len(size),
        "depth_rmse": np.sqrt(losses[:, 0].mean()),
        "gain": summary(losses.mean(0)),
        "interval": ci.tolist(),
        "positive_families": int(sum(gains > 0)),
        "family_gain_range": [min(gains), max(gains)],
        "arm_pairs": count,
        "paired_gain": summary(paired),
    }


def study(folder, download=False):
    if hashlib.sha256((HERE / "TRANSFER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Transfer plan changed")
    groups = family_tables(folder, download)
    train, _ = load(folder, download)
    model = EndModel.fit(train)
    out = {"plan": PLAN, "reference_slope": model.slope}
    for key, opts in [
        ("family", {}),
        ("depth", {"depth": True}),
        ("paired", {"exact": True}),
        ("mother_only", {"source": "mother"}),
        ("father_only", {"source": "father"}),
    ]:
        out[key] = family_arms(model, groups, **opts)
    for key, opts in [
        ("minus_variant", {}),
        ("raw", {"subtract": 0}),
        ("double", {"subtract": 2}),
        ("deeper", {"threshold": 40}),
    ]:
        out[key] = variants(groups, **opts)
    names = [
        "linked_vs_arm",
        "linear_linked_vs_linear_base",
        "quadratic_linked_vs_quadratic_base",
    ]
    tests = out["family"]["tests"]
    swap = out["family"]["contrast"]
    extra = out["minus_variant"]
    checks = {
        "transfer_gain": all(
            tests[k]["gain"] >= 5 and tests[k]["range"][0] > 0 for k in names
        ),
        "transfer_pairing": swap["exact_swap_p"] < 0.05
        and swap["rmse"]["linked"] < swap["rmse"]["absent"],
        "transfer_stress": all(out["depth"]["tests"][k]["gain"] > 0 for k in names)
        and out["paired"]["tests"]["linked_vs_arm"]["gain"] > 0,
    }
    checks["transfer"] = all(checks.values())
    checks["variant"] = (
        extra["gain"]["linear"] >= 5
        and extra["positive_families"] == 6
        and extra["paired_gain"]["linear"] > 0
    )
    out["decision"] = checks
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    result = (
        json.dumps(
            clean(study(opts.directory, opts.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "transfer.json"
    if opts.check:
        if result != path.read_text():
            raise SystemExit("Transfer changed")
        print("Family checks match.")
    else:
        path.write_text(result)
