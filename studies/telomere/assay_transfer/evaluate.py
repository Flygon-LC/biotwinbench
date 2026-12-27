"""Two-way, label-free-at-inference transfer of a simultaneous laboratory signal."""

import argparse
import json
import os
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators import telomere_clinical as sim
from studies.telomere.clinical import sources

HERE = Path(__file__).parent
PLAN = "bbbc56d034ab4dba9ad9d1e4ed045635a523b93561e0b7d965668003658ad4e3"
FILE = "noac278_suppl_supplementary_table_s2.xlsx"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10326481.1/" + FILE
DIGEST = "d4d2e1a67abcef2477aff3fe44a6eafa9a4a6f12204c611b3f342a626c173f24"


def glioma(rows):
    vals = []
    seen = set()
    for r in rows:
        if r[4] not in ("NEG", "POS"):
            continue
        if (
            not r[0]
            or r[0] in seen
            or r[6] not in ("ATRX_mut", "nonATRX_mut")
            or not np.isfinite(r[1])
            or r[1] <= 0
        ):
            raise ValueError("Invalid measured row")
        seen.add(r[0])
        vals.append((r[6] == "ATRX_mut", np.log2(r[1]), r[4] == "POS", False))
    return np.array(vals, float)


def load(folder, download):
    sources.verify(folder / FILE, URL, DIGEST, download)
    sources.verify(folder / "h6.xlsx", *sources.FILES["h6.xlsx"], download)
    with closing(load_workbook(folder / FILE, read_only=True, data_only=True)) as wb:
        b = glioma(wb.active.iter_rows(min_row=2, values_only=True))
    with closing(
        load_workbook(folder / "h6.xlsx", read_only=True, data_only=True)
    ) as wb:
        values = {}
        for row in wb.active.iter_rows(min_row=4, values_only=True):
            v = sources.row(row, True)
            if v is not None:
                if not row[0] or row[0] in values or row[4] not in ("pos", "neg"):
                    raise ValueError("Invalid neuroblastoma assay")
                values[row[0]] = v
        a = np.asarray(list(values.values()), float)[:, [5, 7, 8, 6]]
    if len(a) != 117 or len(b) != 63 or not np.isfinite(a).all():
        raise ValueError("Study inventory")
    return a, b


def hard(x, y):
    v = np.unique(x)
    cut = np.r_[-np.inf, (v[1:] + v[:-1]) / 2, np.inf]
    return cut[np.sum((x[:, None] > cut) != y[:, None], axis=0).argmin()]


def columns(rows):
    a, t = rows[:, :2].T
    return {
        "atrx": a[:, None],
        "ratio": t[:, None],
        "both": np.c_[a, t],
        "square": np.c_[t, t * t],
        "square_both": np.c_[a, t, t * t],
        "product": np.c_[a, t, a * t],
    }


def forecast(train, test, penalty=0.05):
    tr = columns(train)
    te = columns(test)
    y = train[:, 2]
    t = test[:, 1]
    out = {
        "prevalence": np.full(len(t), y.mean()),
        "one": t > 0,
        "two": t > 1,
        "paper": t > np.log2(1.0679),
        "learned": t > hard(train[:, 1], y),
    }
    for k, x in tr.items():
        fit = sim.fit(x, y, np.ones(len(y)), penalty)
        out[k] = fit.probability(te[k])
        if k == "both":
            main = fit
    return out, main


def contrast(train, test, penalty=0.05):
    p, fit = forecast(train, test, penalty)
    y = test[:, 2]
    scores = {k: sim.measure(y, np.ones(len(y)), z.astype(float)) for k, z in p.items()}
    loss = scores["both"]["brier"]
    gains = {
        k: 100 * (1 - loss / v["brier"]) if v["brier"] > 0 else None
        for k, v in scores.items()
        if k != "both"
    }
    delta = {k: v["brier"] - loss for k, v in scores.items() if k != "both"}
    return scores, gains, delta, fit


def shuffle(test, fit, loss):
    rng = np.random.default_rng(341)
    tails = {}
    for j, k in enumerate(("atrx", "ratio")):
        groups = test[:, 0] if j else np.floor(sim.percentiles(test[:, 1]) * 5)
        x = np.tile(test[:, :2], (9999, 1, 1))
        for group in np.unique(groups):
            m = groups == group
            x[:, m, j] = rng.permuted(x[:, m, j], axis=1)
        err = ((fit.probability(x) - test[:, 2]) ** 2).mean(axis=1)
        tails[k] = (1 + np.sum(err <= loss + 1e-12)) / 10000
    return tails


def run(train, test):
    scores, gain, delta, fit = contrast(train, test)
    alt = {str(lam): contrast(train, test, lam)[1] for lam in (0.005, 0.5)}
    alt["known"] = contrast(train[train[:, 3] == 0], test[test[:, 3] == 0])[1]
    rng = np.random.default_rng(1489)
    draws = []
    for i in range(2000):
        tr, te = (a[rng.integers(len(a), size=len(a))] for a in (train, test))
        if any(len(np.unique(d[:, 2])) != 2 for d in (tr, te)):
            continue
        _, g, d, _ = contrast(tr, te)
        draws.append((g, d))
    if len(draws) < 1900:
        raise ValueError("Too few bootstrap fits")

    def bounds(j, k):
        v = [z[j][k] for z in draws if z[j][k] is not None]
        return np.quantile(v, [0.025, 0.975]).tolist() if v else None

    return {
        "train": len(train),
        "test": len(test),
        "positive": int(test[:, 2].sum()),
        "scores": scores,
        "gain": gain,
        "brier_difference": delta,
        "refits": len(draws),
        "gain_ranges": {k: bounds(0, k) for k in gain},
        "difference_ranges": {k: bounds(1, k) for k in gain},
        "zero_error_draws": {k: sum(t[0][k] is None for t in draws) for k in gain},
        "sensitivity": alt,
        "shuffle_tail": shuffle(test, fit, scores["both"]["brier"]),
    }


def passed(r, base, added):
    return bool(
        r["gain"][base] > 5
        and r["gain_ranges"][base][0] > 0
        and r["scores"]["both"]["auc"] > r["scores"][base]["auc"]
        and min(s[base] for s in r["sensitivity"].values()) > 0
        and r["shuffle_tail"][added] < 0.025
    )


def results(folder, download):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    a, b = load(folder, download)
    f, r = run(a, b), run(b, a)
    ratio = all(passed(t, "atrx", "ratio") for t in (f, r))
    both = ratio and all(
        passed(t, "ratio", "atrx")
        and min(t["difference_ranges"][k][0] for k in ("square", "learned")) > 0
        for t in (f, r)
    )
    return {
        "plan": PLAN,
        "to_glioma": f,
        "to_neuroblastoma": r,
        "ratio_met": ratio,
        "both_met": both,
    }


def clean(v):
    if isinstance(v, dict):
        return {k: clean(t) for k, t in v.items()}
    if isinstance(v, list):
        return [clean(t) for t in v]
    return round(float(v), 8) if isinstance(v, (float, np.floating)) else v


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = HERE / "results.json"
    txt = (
        json.dumps(
            clean(results(args.folder, args.download)), allow_nan=False, indent=2
        )
        + "\n"
    )
    if args.check:
        if out.read_text() != txt:
            raise ValueError("Scores changed")
        print("Both directions reproduced")
    else:
        out.write_text(txt)
