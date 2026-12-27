"""Reconstruct the simple fits from named tables without the paired-model code."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def data(fresh, clinical):
    blood = read("fresh")["markers"] if fresh else read_from_st5()
    table = read("fresh_clinical" if fresh else "susceptibility")
    records = read("fresh_ehr" if fresh else "ehr")
    if table["source"] != 90984755 or records["source"] != 90399720:
        raise ValueError("Cohorts reversed")
    source, outcome = (records, table) if clinical else (table, records)
    found = sorted(set(source["aligned"]) & set(outcome["aligned"]) & set(blood))
    # Keep blood SNP allele coding as supplied, without switching to minor alleles.
    return np.array(found), np.array(
        [
            [
                int(blood[k][0].split(":")[0]),
                source["aligned"][k][0],
                -blood[k][2],
                *outcome["aligned"][k][:2],
            ]
            for k in found
        ]
    ).T


def read_from_st5():
    d = json.loads((ROOT.parent / "genetics/summary.json").read_text())
    out = {}
    for r in d["uk"]:
        if r[0] != "PC1" or r[1] > 22:
            continue
        c, p, a, b = r[1], r[2], r[4], r[5]
        for lhs, rhs in [(a, b), (b, a)]:
            key = f"{c}:{p}:{lhs}:{rhs}"
            if key in d["us"]["EUR"]:
                f, v, _ = d["us"]["EUR"][key]
                if rhs == a:
                    v, f = -v, 1 - f
                if 0.01 <= f <= 0.99 and abs(r[8] - f) <= 0.1:
                    out[r[3]] = [key, f, v]
    return out


def audit(clinical):
    label = "clinical" if clinical else "ehr"
    saved = read("holdout")[label]
    previous = read("replication")[label]
    _, (ch, x, b, y, se) = data(False, clinical)
    ids, (c, s, t, z, w) = data(True, clinical)
    out = {}

    def fit(mask, pair):
        a = np.column_stack([x, b] if pair else [x])[mask] / se[mask, None]
        return np.linalg.solve(a.T @ a, a.T @ (y[mask] / se[mask]))

    errors = []
    for both in [False, True]:
        beta = fit(ch > 0, both)
        prediction = s * beta[0] + (t * beta[1] if both else 0.0)
        cv = np.zeros(len(y))
        for g in set(ch):
            use = ch == g
            coeff = fit(~use, both)
            cv[use] = x[use] * coeff[0] + (b[use] * coeff[1] if both else 0.0)
        name = "joint" if both else "lung"
        for arr, reported in [
            (((cv - y) / se) ** 2, previous),
            (((prediction - z) / w) ** 2, saved),
        ]:
            np.testing.assert_allclose(
                arr.mean(), reported["mse"][name], atol=1e-7, rtol=0
            )
        out[name] = [round(v, 6) for v in beta.tolist()]
        errors.append(((prediction - z) / w) ** 2)
    baseline, joint = errors
    null = (z / w) ** 2
    np.testing.assert_allclose(null.mean(), saved["mse"]["zero"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        [saved["contribution"][i] for i in ids], baseline - joint, atol=1e-7, rtol=0
    )

    def gain(keep):
        return {
            k: round(float(100 * (1 - joint[keep].sum() / d[keep].sum())), 5)
            for k, d in {
                "lung": baseline,
                "zero": null,
                "half": ((s * 0.5 - z) / w) ** 2,
            }.items()
        }

    out["without_site"] = gain(ids != "rs61638232")
    out["without_chr"] = {str(int(g)): gain(c != g) for g in set(c)}
    blood = t * z > 0
    lung = s * z > 0
    out["directions"] = {
        "only_blood": int((blood & ~lung).sum()),
        "only_lung": int((lung & ~blood).sum()),
        "both": int((lung & blood).sum()),
        "neither": int((~lung & ~blood).sum()),
    }
    rng = np.random.default_rng(50123)
    groups = np.unique(c)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    n = np.array([(c == g).sum() for g in groups])
    for k, values in [
        ("blood_vs_lung", blood.astype(float) - lung),
        ("blood_vs_chance", blood - 0.5),
    ]:
        d = np.array([values[c == g].sum() for g in groups])
        out[k] = np.round(
            np.quantile(
                100 * d[draws].sum(axis=1) / n[draws].sum(axis=1), [0.025, 0.975]
            ),
            4,
        ).tolist()
    return out


def study():
    return {"clinical": audit(True), "ehr": audit(False)}
