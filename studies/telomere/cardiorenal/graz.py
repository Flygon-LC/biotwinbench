"""Independent-site ranking diagnostic. No time-specific validation in Austria."""

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_cardiorenal import (
    PENALTIES,
    folds,
    resample,
    solve,
    standardize,
    values,
)

from .sources import verify

FILE = {
    "graz.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC12040207.1/pone.0321491.s001.xlsx",
        "538a3f9165cb5dafeb587f495fde0b1629889c53ad11a0c7e3413f4212cd0eee",
    )
}


def load(folder, fetch=False):
    import pandas as pd

    d = pd.read_excel(
        verify(folder, fetch, FILE) / "graz.xlsx",
        usecols=[
            "ALTER_DES_PATIENTEN.1",
            "sex_num",
            "Nikotin_num.1",
            "IDDM_num.1",
            "NIDDM_num.1",
            "ln_EW_orig_L_PBNPL1_corr",
            "EW_orig_L_TNT_corr_napara",
            "BMI_corr.1",
            "death",
        ],
    )
    x = np.column_stack(
        [
            d["ALTER_DES_PATIENTEN.1"],
            1 - d.sex_num,
            d["Nikotin_num.1"],
            d["IDDM_num.1"] + d["NIDDM_num.1"],
            d.ln_EW_orig_L_PBNPL1_corr,
            1000 * d.EW_orig_L_TNT_corr_napara,
            d["BMI_corr.1"],
        ]
    )
    if (
        x.shape != (367, 7)
        or not np.all(np.isfinite(x[:, :6]))
        or not np.isin(x[:, 1:4], [0, 1]).all()
        or not np.isin(d.death, [0, 1]).all()
        or d.death.sum() != 53
        or (x[:, 5] <= 5).sum() != 289
        or round(np.median(np.exp(x[:, 4]))) != 363
        or list(x[:, 1:4].sum(0)) != [141, 177, 143]
    ):
        raise ValueError("Graz mapping no longer matches Table 1")
    return x, d.death.to_numpy()


def matrix(x, mode, bmi):
    age = x[:, 0] - 60
    parts = [x[:, :4], age**2, age * x[:, 1]]
    if bmi:
        parts.extend([x[:, 6], (x[:, 6] - 25) ** 2])
    if mode in ("bnp", "both"):
        parts.append(x[:, 4])
    if mode in ("tnt", "both"):
        parts.append(np.log(np.maximum(5, x[:, 5])))
    return np.column_stack(parts)


def predict(x, y, w, test, penalty):
    center, sd = standardize(x, w)
    beta = solve((x - center) / sd, y, w, penalty)
    return values((test - center) / sd, beta)


def auc(score, npos):
    """Cases first, ties worth half."""
    return (rankdata(score)[:npos].sum() - npos * (npos + 1) / 2) / (
        npos * (len(score) - npos)
    )


def weighted_auc(score, flag, w):
    """Pairwise probability with exact tie handling for fractional survey replicates."""
    _, index = np.unique(score, return_inverse=True)
    pos = np.bincount(index, weights=flag * w)
    neg = np.bincount(index, weights=(1 - flag) * w)
    return (pos @ (neg.cumsum() - 0.5 * neg)) / (pos.sum() * neg.sum())


def shared(x):
    if x.shape[1] != 30:
        raise ValueError("Need expanded inputs")
    return np.column_stack([x[:, [0, 1, 4, 28]], np.log(x[:, 18]), x[:, 19], x[:, 2]])


def delta(d):
    return {"auc_gain": d[0], "ci": np.quantile(d[1:], [0.025, 0.975])}


def diagnostic(train, test, bmi=False, overlap=False, reps=1200, surveys=()):
    x = train.x
    if x.shape[1] != 30:
        raise ValueError("Need expanded inputs")
    # x[28] is diabetes from the added eight controls.
    raw = shared(x)
    y = train.y[:, 1]
    ext, flag = test
    keep = np.ones(len(ext), bool)
    if bmi:
        keep &= np.isfinite(ext[:, 6])
    if overlap:
        keep &= (ext[:, 0] >= 40) & (ext[:, 0] < 80)
    ext = ext[keep]
    flag = flag[keep]
    rng = np.random.default_rng(209)
    w = np.vstack([np.ones(len(x)), resample(train.unit, reps, rng)])
    samples = []
    for cls in (1, 0):
        j = np.flatnonzero(flag == cls)
        samples.append(np.vstack([j, rng.choice(j, (reps, len(j)))]))
    npos = samples[0].shape[1]
    indices = np.hstack(samples)
    cv = folds(train.unit)
    scores = {}
    out = {"n": len(ext), "events": npos, "models": {}, "contrasts": {}}
    us = {}
    weights = {}
    for year, p in surveys:
        weights[year] = np.vstack([np.ones(len(p.x)), resample(p.unit, reps, rng)])
        us[year] = {}
    for mode in ("base", "bnp", "tnt", "both"):
        z = matrix(raw, mode, bmi)
        q = matrix(ext, mode, bmi)
        loss = np.zeros(len(PENALTIES))
        for k in range(5):
            f = cv != k
            for i, reg in enumerate(PENALTIES):
                pred = predict(z[f], y[f], np.ones(f.sum()), z[~f], reg)
                loss[i] += np.sum((pred - y[~f]) ** 2)
        reg = PENALTIES[loss.argmin()]
        combined = np.vstack([q, *[matrix(shared(p.x), mode, bmi) for _, p in surveys]])
        scores[mode] = np.empty(reps + 1)
        for year, _ in surveys:
            us[year][mode] = np.empty(reps + 1)
        for j, row in enumerate(w):
            pred = predict(z, y, row, combined, reg)
            scores[mode][j] = auc(pred[indices[j]], npos)
            offset = len(q)
            for year, p in surveys:
                block = pred[offset : offset + len(p.x)]
                us[year][mode][j] = weighted_auc(block, p.y[:, 1], weights[year][j])
                offset += len(block)
        out["models"][mode] = {"auc": scores[mode][0], "penalty": reg}
    for m in ("base", "bnp", "tnt"):
        diff = scores["both"] - scores[m]
        out["contrasts"][m] = {
            "auc_gain": diff[0],
            "ci": np.quantile(diff[1:], [0.025, 0.975]),
        }
    if surveys:
        gap = scores["tnt"] - scores["bnp"]
        out["tnt_vs_bnp"] = delta(gap)
        out["survey"] = {}
        for year, risks in us.items():
            gap_us = risks["tnt"] - risks["bnp"]
            out["survey"][year] = {
                "models": {k: v[0] for k, v in risks.items()},
                "tnt_vs_bnp": delta(gap_us),
                "graz_minus_us": delta(gap - gap_us),
            }
    return out


def analyze(extended, folder):
    train = extended[0]
    test = load(folder)
    return {
        "all": diagnostic(
            train, test, surveys=list(zip(("2001", "2003"), extended[1:], strict=True))
        ),
        "bmi": diagnostic(train, test, bmi=True),
        "ages": diagnostic(train, test, overlap=True),
    }
