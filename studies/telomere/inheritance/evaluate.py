"""Transfer between two published studies of blood telomere inheritance."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_inheritance import EndModel

from .refit import refits
from .sources import load

HERE = Path(__file__).resolve().parent
PLAN = "8e1abc5840cc868058d0bd8a80c1ff5466269f9242f34f3ff6f648ab590886aa"


def offset(score, y, chrom):
    """Estimate the child level from other chromosomes only."""
    return score + np.array([(y - score)[chrom != k].mean() for k in chrom])


def contrast(y, base, step, chrom, side):
    """Within-chromosome pairing. Compare correct, absent, and reversed links."""
    d = []
    for k in np.unique(chrom):
        ii = np.flatnonzero(chrom == k)
        if len(ii) == 2:
            i, j = ii[np.argsort(side[ii])]
            d.append(((y[i] - base[i]) - (y[j] - base[j]), step[i] - step[j]))
    truth, change = np.asarray(d).T
    # Relative to the observed pairing, swapping a set increases total
    # squared error by four times the corresponding sum of products.
    sums = np.zeros(1)
    for v in truth * change:
        sums = np.concatenate([sums, sums + v])
    return {
        "pairs": len(d),
        "exact_swap_p": float(np.mean(sums <= 1e-6)),
        "rmse": {
            name: float(np.sqrt(np.mean((truth - coef * change) ** 2)))
            for name, coef in [("linked", 1), ("absent", 0), ("swapped", -1)]
        },
    }


def comparisons(y, models, chrom, links):
    blocks = np.unique(chrom)
    incidence = (blocks[:, None] == chrom).astype(float)
    rng = np.random.default_rng(529138)
    draws = rng.multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), size=5000
    )
    weight = draws @ incidence
    deleted = 1 - incidence
    loss = {k: (v - y) ** 2 for k, v in models.items()}
    report = {}
    for linked, control in links:
        a, b = loss[linked], loss[control]
        reduction = 100 * (1 - a.sum() / b.sum())
        ci = np.percentile(100 * (1 - (weight @ a) / (weight @ b)), [2.5, 97.5])
        omit = 100 * (1 - (deleted @ a) / (deleted @ b))
        report[linked + "_vs_" + control] = {
            "gain": reduction,
            "range": ci.tolist(),
            "deletion": [omit.min(), omit.max()],
        }
    return {
        "ends": len(y),
        "chromosomes": len(blocks),
        "rmse": {k: np.sqrt(v.mean()) for k, v in loss.items()},
        "tests": report,
    }


def analyze(model, paths, mode="last"):
    two = mode == "two"
    first = mode == "first"
    if mode not in ("first", "last", "two"):
        raise ValueError("Unknown mode")
    paths = [
        t
        for t in paths
        if t.second is not None
        and (not (first or two) or t.first is not None)
        and (first or t.third is not None)
    ]
    features = []
    for t in paths:
        role = t.origin if first else "mother"
        x = t.first if first else t.second
        y = t.second if first else t.third
        anchor, base = model.means[t.arm, role]
        linked = model.step(t.arm, role, x)
        if two:
            linked = model.step(t.arm, role, model.step(t.arm, t.origin, t.first))
        features.append(
            (
                y,
                anchor,
                base,
                float(t.origin == "father"),
                float(t.side == "q"),
                x - anchor,
                linked,
                x,
            )
        )
    y, anchor, base, gf, q, deviation, linked, x = np.array(features).T
    chrom = np.array([t.number for t in paths])
    side = np.array([t.side for t in paths])
    external = {"arm": base, "linked": linked, "unit": base + deviation}
    if two:
        # Unit persistence in a two-step model also uses both population offsets.
        external["unit"] = np.array(
            [
                model.means[t.arm, "mother"][1]
                - model.means[t.arm, "mother"][0]
                + model.means[t.arm, t.origin][1]
                + t.first
                - model.means[t.arm, t.origin][0]
                for t in paths
            ]
        )
        external["observed_mother"] = base + model.slope * deviation
    return score(
        np.column_stack([anchor, base, gf, q]), y, chrom, side, deviation, external, two
    )


def score(features, y, chrom, side, deviation, external, two=False):
    base, linked = external["arm"], external["linked"]
    fits = {k: offset(f, y, chrom) for k, f in external.items()}
    fits["constant"] = offset(np.zeros_like(y), y, chrom)
    pairs = [("linked", c) for c in fits if c != "linked"]
    if not two:
        for kind in ["linear", "quadratic"]:
            names = [kind + "_base", kind + "_linked", kind + "_free"]
            values = refits(
                features, y, chrom, deviation, linked - base, kind == "quadratic"
            )
            fits.update(zip(names, values))
            pairs.extend([(names[1], names[0]), (names[1], names[2])])
    summary = comparisons(y, fits, chrom, pairs)
    summary["uncalibrated"] = {
        key: {
            "r": np.corrcoef(score, y)[0, 1],
            "rmse": np.sqrt(np.mean((score - y) ** 2)),
            "bias": (score - y).mean(),
        }
        for key, score in external.items()
    }
    summary["contrast"] = contrast(y, base, linked - base, chrom, side)
    return summary


def gates(r):
    primary = r["daughter"]
    tests = primary["tests"]
    names = [
        "linked_vs_arm",
        "linear_linked_vs_linear_base",
        "quadratic_linked_vs_quadratic_base",
    ]
    specificity = primary["contrast"]
    checks = {
        "adjusted_gains": all(
            tests[name]["gain"] >= 5 and tests[name]["range"][0] > 0 for name in names
        ),
        "pairing": specificity["rmse"]["linked"] < specificity["rmse"]["absent"]
        and specificity["exact_swap_p"] < 0.05,
        "earlier_and_exclusion": all(
            r[key]["tests"]["linked_vs_arm"]["gain"] > 0
            for key in ("mother", "drop_short")
        ),
    }
    passed = all(checks.values())
    return dict(
        **checks,
        signal=passed,
        superiority=passed
        and all(
            tests[s + "_linked_vs_" + s + "_free"]["range"][0] > 0
            for s in ("linear", "quadratic")
        ),
    )


def study(folder, download=False):
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    train, paths = load(folder, download)
    model = EndModel.fit(train)
    if len(model.means) != 88:
        raise ValueError("Missing reference estimates")
    keep = [t for t in paths if t.side != "p" or t.number not in (13, 14, 15, 21, 22)]
    out = {
        "plan": PLAN,
        "training_pairs": len(train),
        "slope": model.slope,
        "daughter": analyze(model, paths),
        "drop_short": analyze(model, keep),
        "mother": analyze(model, paths, "first"),
        "two_step": analyze(model, paths, "two"),
    }
    out["decision"] = gates(out)
    return out


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 7)
    return x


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
    path = HERE / "results.json"
    if opts.check:
        if result != path.read_text():
            raise SystemExit("Inheritance results changed")
        print("Inheritance replay matches.")
    else:
        path.write_text(result)
