"""Separate check in two further US analysis groups after the EUR finding."""

from collections import Counter

import numpy as np

from biotwinbench.simulators.telomere_genetics import (
    alternatives,
    disagreement,
    predict,
)

from . import sources as src
from .evaluate import arrays, paired, randomize, rnd, summaries

EXTRA = {
    "AFR": src.ZEN_AFR,
    "AMR": src.ZEN_AMR,
}
CHECKS = ("DOC2B", "HBB", "TERC", "TERT", "STN1")


def build(folder, data, group):
    rows = data[0]
    refs = [r for r in src.table(folder / src.ST7, 7) if r[:2] == ("AoU", group)]
    keys = {k for r in rows[1:] for k in src.keys(r)}
    us = src.summary(folder / EXTRA[group], keys | {r[2][3:] for r in refs})
    usable = [r for r in refs if r[2][3:] in us]
    checks = sum(
        r[2].endswith(":" + r[4])
        and abs(us[r[2][3:]][0] - float(r[5])) < 0.011
        and float(r[6]) * us[r[2][3:]][1] > 0
        for r in usable
    )
    if checks != len(usable) or not checks:
        raise ValueError((group, "Orientation check", checks, len(usable)))
    return us, {"listed": len(refs), "verified": checks}


def exact(data, us):
    rows, uk = data[:2]
    out = {}
    for gene in CHECKS:
        trait = "qPCR" if gene == "HBB" else "TelSeq"
        (r,) = [r for r in rows if r[0] == trait and r[13] == gene]
        v = src.align(r, us)
        if v is None:
            out[gene] = None
            continue
        f, y, se = v
        q = src.align(r, uk)[1]
        seq = None if gene == "HBB" else r[10]
        if gene == "DOC2B":
            ok = abs(y - q) < abs(y - seq)
        elif gene == "HBB":
            ok = abs(y) < abs(y - q)
        else:
            ok = y * seq > 0
        out[gene] = {
            "id": r[3],
            "a1": r[5],
            "uk_frequency": r[8],
            "sequence": seq,
            "pcr": q,
            "us_frequency": rnd(f),
            "us": y,
            "se": se,
            "interval": [rnd(y - 1.96 * se), rnd(y + 1.96 * se)],
            "match": ok,
        }
    return out


def sample(data, us):
    pool, selection = src.candidates(data[0], "PC1")
    panel = []
    lost = Counter()
    for r in pool:
        if any(all(k in d for k in src.keys(r)) for d in (data[1], us)):
            lost["ambiguous"] += 1
            continue
        q = src.align(r, data[1])
        v = src.align(r, us)
        if not q or abs(q[0] - r[8]) > 0.1:
            lost["uk_missing_or_shifted"] += 1
            continue
        if not v:
            lost["us_missing"] += 1
            continue
        panel.append(
            {
                "chrom": r[1],
                "locus": r[6],
                "gene": r[13],
                "seq": 2 * np.sqrt(0.77) * r[10] - q[1],
                "pcr": q[1],
                "pc": r[10],
                "distance": r[14],
                "z": abs(r[10] / r[11]),
                "se": v[2],
                "y": v[1],
                "flag": bool(disagreement(r[10], q[1], r[11], q[2])),
            }
        )
    return panel, {**selection, **lost, "paired": len(panel)}


def models(panel):
    seq, q, d, y, se, g = arrays(panel)
    pc = np.array([r["pc"] for r in panel])
    flag = np.array([r["flag"] for r in panel])
    pred = predict(seq, q, d, y, se, g)
    pred.update(alternatives(pc, flag, seq, q, y, se, g))
    return pred, pc, flag


def assess(panel):
    pred, pc, flag = models(panel)
    seq, q, _d, y, se, g = arrays(panel)
    losses = {k: ((v - y) / se) ** 2 for k, v in pred.items()}
    gains = paired(losses, g, "screen")
    z = np.array([r["z"] for r in panel])
    perm = randomize(flag, z, lambda masks: pc * (~masks), y, se, g)
    scores = summaries(pred, y, se)
    if perm["observed"] != scores["screen"]["loss"]:
        raise ValueError("Wrong observed loss")

    def delete(subset):
        alt = models(subset)[0]
        y, s = arrays(subset)[3:5]
        loss = {k: np.sum(((v - y) / s) ** 2) for k, v in alt.items()}
        return {
            k: rnd(100 * (1 - loss["screen"] / v))
            for k, v in loss.items()
            if k != "screen"
        }

    omitted = {
        str(c): delete([r for r in panel if r["chrom"] != c]) for c in np.unique(g)
    }
    flagged = [r["gene"] for r in panel if r["flag"]]
    single = {name: delete([r for r in panel if r["gene"] != name]) for name in flagged}
    reduced = delete([r for r in panel if r["gene"] not in CHECKS[:2]])
    passed = perm["p"] < 0.05 and all(
        v["gain"] >= 5
        and v["interval"][0] > 0
        and v["worst_omission"] > 0
        and reduced[k] > 0
        and all(row[k] > 0 for row in omitted.values())
        for k, v in gains.items()
    )
    return {
        "flagged": flagged,
        "n": len(panel),
        "scores": scores,
        "comparisons": gains,
        "shuffle": perm,
        "drop_pair": reduced,
        "drop_flag": single,
        "omit_chrom": omitted,
        "passed": passed,
        "uncalibrated": summaries(
            {
                "screen": pc * (~flag),
                "pc1": pc,
                "sequence": seq,
                "pcr": q,
                "average": (seq + q) / 2,
            },
            y,
            se,
        ),
    }


def report(data, targets):
    result = {}
    for group, (us, orientation) in targets.items():
        panel, selection = sample(data, us)
        result[group] = {
            "orientation": orientation,
            "selection": selection,
            "exact": exact(data, us),
            "screen": assess(panel),
        }
    pooled = {}
    for gene in CHECKS:
        rows = [result[k]["exact"][gene] for k in EXTRA]
        if None in rows:
            pooled[gene] = None
            continue
        w = [1 / r["se"] ** 2 for r in rows]
        b = np.average([r["us"] for r in rows], weights=w)
        margin = 1.96 / sum(w) ** 0.5
        pooled[gene] = {
            "us": rnd(b),
            "interval": [rnd(b - margin), rnd(b + margin)],
            "both": all(r["match"] for r in rows),
        }
    lo, hi = pooled["DOC2B"]["interval"] if pooled["DOC2B"] else (-1, 1)
    check = (
        all(pooled[g] and pooled[g]["both"] for g in CHECKS if g != "HBB")
        and not lo <= result["AFR"]["exact"]["DOC2B"]["sequence"] <= hi
    )
    return {
        "groups": result,
        "pooled": pooled,
        "discrepancy_replicated": bool(check),
        "general_gain": all(result[k]["screen"]["passed"] for k in EXTRA),
    }


def context(data, groups):
    """Exploratory ranking across sites after the failure to find two controls."""
    panel, _ = src.panel(data, "TelSeq")
    values = {name: {} for name in groups}
    for obs in panel:
        (r,) = [r for r in data[0][1:] if r[0] == "TelSeq" and r[6] == obs["locus"]]
        for name, (records, _) in groups.items():
            if sum(k in records for k in src.keys(r)) != 1:
                continue
            v = src.align(r, records)
            if v is None:
                continue
            _, y, se = v
            values[name][r[3]] = (r[10], r[11], y, se)
    shared = set.intersection(*(set(v) for v in values.values()))

    def ranks(rows, ids):
        ids = sorted(ids)
        x, s, y, u = np.asarray([rows[i] for i in ids]).T
        idx = ids.index("rs112312375")

        def score(pred):
            diff = np.abs(pred - y) / np.hypot(s, u)
            return {"rank": int(1 + np.sum(diff > diff[idx])), "gap": rnd(diff[idx])}

        # Sensitivity using a US scale fit on other chromosomes, with its own
        # uncertainty deliberately excluded from this descriptive ranking.
        chrom = {r[3]: r[1] for r in data[0][1:] if r[0] == "TelSeq"}
        g = np.array([chrom[k] for k in ids])
        scaled = np.empty_like(x)
        for c in np.unique(g):
            tr = g != c
            slope = np.sum(x[tr] * y[tr] / u[tr] ** 2) / np.sum((x[tr] / u[tr]) ** 2)
            scaled[~tr] = x[~tr] * slope
        diff = np.abs(scaled - y) / np.hypot(s * scaled / x, u)
        return {
            "n": len(ids),
            "same_sign": int(np.sum(x * y > 0)),
            "direct": score(x),
            "scaled": {
                "rank": int(1 + np.sum(diff > diff[idx])),
                "gap": rnd(diff[idx]),
            },
        }

    return {
        k: {"available": ranks(v, v), "common": ranks(v, shared)}
        for k, v in values.items()
    }
