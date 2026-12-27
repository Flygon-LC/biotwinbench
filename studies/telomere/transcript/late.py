"""Exploratory age curve across all admissible completions of the fibroblast plot."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pymupdf

from biotwinbench.simulators.telomere_transcript import (
    certified_gain,
    correlation_form,
    error_forms,
    gain_envelope,
)

from .origin import join, read
from .sources import check, sheet, verify
from .totals import bounds, scatter


def compute(folder):
    path = verify(folder, False)
    with ZipFile(path / "sup.zip") as z:
        meta = sheet(BytesIO(z.read("Supplementary Table 7_Hsieh_.xlsx")))[2:]
    group = join(meta, *read(path, False))["Fibroblast"]
    age = np.array([a for a, _, _ in group])
    key = np.array(
        [
            k + " " + v["Sex"].lower() + " " + v["source_name_ch1"].lower()
            for _, k, v in group
        ]
    )
    with pymupdf.open(path / "paper.pdf") as doc:
        obs, _, top, cut = scatter(doc, "Fibroblast", age)
    out = {}
    known = np.concatenate([np.full(len(s), a) for a, s in obs.items()])
    missing = np.concatenate(
        [np.full(sum(age == k) - len(s), k) for k, s in obs.items()]
    )
    check(len(known) == 128 and len(missing) == 4)
    y = np.zeros((len(age), 5))
    y[:128, 0] = np.concatenate(list(obs.values()))
    y[128:, 1:] = np.eye(4)
    x = np.r_[known, missing]
    base = np.column_stack([np.ones(len(x)), (x - 60) / 10])
    model = {
        "mean": base[:, :1],
        "linear": base,
        "quadratic": np.column_stack([base, base[:, 1] ** 2]),
    }
    for k in [70, 75, 80]:
        model[str(k)] = np.column_stack([base, np.maximum(0, x - k) / 10])
    rng = np.random.default_rng(407)
    trials = y @ np.vstack([np.ones(10000), rng.uniform(0, top, (4, 10000))])
    centered = trials - trials.mean(0)
    correlations = ((x - x.mean()) @ centered) / (len(x) * x.std() * trials.std(0))
    feasible = np.where(np.abs(correlations - 0.37) < 0.005)[0]
    check(len(feasible) > 0)
    out["example_r"] = float(correlations[feasible[0]])
    out["conditional"] = {}
    # Exploratory examples chosen after inspecting the bounds. No imputed values
    # enter the primary estimates. Check actual refits independently.
    check(missing.tolist() == [43, 66, 67, 84])
    out["completions"] = {}
    for example, unseen in [("middle", [6] * 4), ("extreme", [1, 70, 78, 68])]:
        full = y @ np.r_[1, unseen]
        r = np.corrcoef(x, full)[0, 1]
        check(round(r, 2) == 0.37)
        record = {"r": float(r)}
        for label, groups in [("year", x), ("decade", x // 10)]:

            def sse(z, groups=groups, full=full):
                sq = 0.0
                for g in np.unique(groups):
                    train = groups != g
                    beta = np.linalg.pinv(z[train]) @ full[train]
                    sq += np.sum((full[~train] - z[~train] @ beta) ** 2)
                return sq

            record[label] = 100 * (1 - sse(model["75"]) / sse(model["quadratic"]))
        out["completions"][example] = record
    for name, overlap in [("axis", False), ("overprint", True)]:
        low = np.array([min(obs[i]) if overlap else 0 for i in missing])
        high = np.array([max(obs[i]) if overlap else top for i in missing])
        d = {"stratified": bounds(age, key, obs, top, cut, overlap)["adjusted"]}
        for split, fold in [("year", x), ("decade", x // 10)]:
            forms = {k: error_forms(x, z, y, fold) for k, z in model.items()}
            if not overlap:
                out["conditional"][split] = {
                    str(r): {
                        ref: certified_gain(
                            forms[ref],
                            forms["75"],
                            correlation_form(x, y, r),
                            low,
                            high,
                        )
                        for ref in ["mean", "linear", "quadratic"]
                    }
                    for r in [0.365, 0.360]
                }
            d[split] = {
                f"{alt}_over_{ref}": gain_envelope(forms[ref], forms[alt], low, high)
                for alt, ref in [
                    ("linear", "mean"),
                    ("quadratic", "linear"),
                    ("75", "mean"),
                    ("75", "linear"),
                    ("75", "quadratic"),
                    ("70", "linear"),
                    ("80", "linear"),
                ]
            }
        out[name] = d
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(compute(sys.argv[1]), indent=2))
