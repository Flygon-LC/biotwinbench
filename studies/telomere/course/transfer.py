"""Cross-sectional disability transfer, with separate time-ordered stress tests."""

import argparse
import json
import os
from hashlib import sha256
from statistics import NormalDist

import numpy as np

from biotwinbench.simulators.telomere_course import project, solve
from studies.telomere.recovery.evaluate import clean
from studies.telomere.tissues.sources import verify

from .evaluate import HERE, diff
from .sources import load

PLAN = "b26cb7736abdf75416cb986d0de563cff5468a6a4021512458edbf3be54c8741"
MX = "rrms-31616429.xlsx"
FILES = {
    MX: (
        "https://ndownloader.figshare.com/files/31616429",
        "a34dd2e09964aaa30e232679cb739740b4d94f3b4dd99cd15c21cf207c5516d8",
    )
}


def mexico(folder, download=False):
    import openpyxl

    path = verify(folder, download, FILES) / MX
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        header, *rows = book["Hoja1"].values
    finally:
        book.close()
    if (
        tuple(header)
        != ("mtDNAG1", "AGE_G1", "TIME", "SEX", "LOGREGR_Pred2", "OCOK", "TLT")
        or len(rows) != 75
    ):
        raise ValueError("Incorrect workbook")
    d = np.array([[r[1], r[3] == 2, r[2], r[6], r[5]] for r in rows], float)
    for g, n, age, sex, years in [(0, 50, 37.7, 33, 7.78), (1, 25, 43.04, 17, 10.26)]:
        subset = d[d[:, 4] == g]
        if len(subset) != n or not np.allclose(
            subset[:, :3].mean(0), [age, sex / n, years]
        ):
            raise ValueError("Unverified outcome label")
    out = d[np.isfinite(d).all(1)]
    if len(out) != 71 or np.any(out[:, 3] <= 0):
        raise ValueError("Unexpected positives")
    return out


def germany(d, year):
    score = d.clinical[:, 4] if year == 0 else d.disability[:, year - 1]
    y = np.where(
        np.isfinite(score + d.clinical[:, 4]), (score >= 3.5).astype(float), np.nan
    )
    return np.column_stack((d.clinical[:, :3], d.ratios.mean(1), y))


def features(rows, kind):
    x = rows[:, :, :3]
    if kind == "quadratic":
        i, j = np.triu_indices(3)
        x = np.concatenate((x, x[:, :, i] * x[:, :, j]), axis=2)
    v = rows[:, :, 3]
    if kind == "rank":
        if len(rows) != 1:
            raise ValueError("Ranks only for unresampled comparison")
        lower = (v[0, None, :] < v[0, :, None]).sum(1)
        equal = (v[0, None, :] == v[0, :, None]).sum(1)
        q = (lower + 0.5 * equal) / v.shape[1]
        t = np.array([[NormalDist().inv_cdf(u) for u in q]])
    else:
        t = np.log(v)
    s = t.std(1, keepdims=True)
    if (s < 1e-12).any():
        raise ValueError("No variation")
    return x, ((t - t.mean(1, keepdims=True)) / s)[:, :, None]


def fits(src, test, kind):
    if src.ndim != 3 or test.ndim != 3 or src.shape[0] != test.shape[0]:
        raise ValueError("Mismatched batches")
    a, b = features(src, kind)
    u, v = features(test, kind)
    x = np.concatenate((a, u), 1)
    t = np.concatenate((b, v), 1)
    w = np.concatenate(
        (np.isfinite(src[:, :, 4]).astype(float), np.zeros(test.shape[:2])), 1
    )
    y = np.concatenate((np.nan_to_num(src[:, :, 4]), np.zeros(test.shape[:2])), 1)
    options = {"clinical": x, "linked": np.concatenate((x, t), 2), "only": t}
    return {
        k: solve(z, y, w, np.zeros_like(y), 0.25)[:, src.shape[1] :]
        for k, z in options.items()
    }


def cross(train, test, kind):
    valid = np.isfinite(test[:, 4])
    y = test[valid, 4]
    pred = fits(train[None], test[None], kind)
    err = {k: (p[0, valid] - y) ** 2 for k, p in pred.items()}
    out = {
        "n": len(y),
        "positive": int(y.sum()),
        "brier": {k: v.mean() for k, v in err.items()},
        "gain": diff(err["clinical"], err["linked"]),
    }
    if kind in ("linear", "quadratic"):
        rng = np.random.default_rng(138)
        a = train[rng.integers(len(train), size=(2000, len(train)))]
        b = test[rng.integers(len(test), size=(2000, len(test)))]
        ok = np.all(
            np.stack([(a[:, :, 4] == q).any(1) for q in (0, 1)]), 0
        ) & np.isfinite(b[:, :, 4]).any(1)
        gains = []
        for i in np.array_split(np.flatnonzero(ok), 40):
            p = fits(a[i], b[i], kind)
            z = b[i, :, 4]
            gains.extend(
                np.nanmean((p["clinical"] - z) ** 2 - (p["linked"] - z) ** 2, axis=1)
            )
        out["n_refit"] = len(gains)
        out["refit"] = np.quantile(gains, [0.025, 0.5, 0.975]).tolist()
        x = test[valid]
        s = x[:, 1] * 2
        for sex in (0, 1):
            j = x[:, 1] == sex
            s[j] += x[j, 0] >= np.median(x[j, 0])
        shuffled = np.tile(test, (999, 1, 1))
        indices = np.flatnonzero(valid)
        for group in np.unique(s):
            j = indices[s == group]
            shuffled[:, j, 3] = rng.permuted(shuffled[:, j, 3], axis=1)
        p = np.vstack(
            [
                fits(np.broadcast_to(train, (len(batch), *train.shape)), batch, kind)[
                    "linked"
                ][:, valid]
                for batch in np.array_split(shuffled, 20)
            ]
        )
        out["shuffle_worse"] = np.mean(
            np.mean((p - y) ** 2, axis=1) > err["linked"].mean() + 1e-12
        )
    return out


def local(d, year):
    data = germany(d, year)
    eligible = np.isfinite(data[:, 4])
    x = np.column_stack((data[eligible, :3], d.clinical[eligible, 4]))
    t = data[eligible, 3]
    y = data[eligible, 4]
    simple = project(x, y, t, mode="clinical")[0]
    plus = project(np.column_stack([x, np.log(t)]), y, t, mode="clinical")[0]
    return {
        "repeat": np.mean(((x[:, 3] >= 3.5) - y) ** 2),
        "clinical": np.mean((simple - y) ** 2),
        "linked": np.mean((plus - y) ** 2),
        "gain": diff((simple - y) ** 2, (plus - y) ** 2),
    }


def analyze(d, m):
    cut = np.delete(m, np.argmin(m[:, 3]), axis=0)
    out = {}
    for k in ["germany", "mexico", "year5", "year10"]:
        year = {"year5": 5, "year10": 10}.get(k, 0)
        g = germany(d, year)

        def check(sample, kind, g=g, key=k):
            return cross(g, sample, kind) if key == "mexico" else cross(sample, g, kind)

        out[k] = {u: check(m, u) for u in ("linear", "quadratic", "rank")}
        out[k]["omit_min"] = check(cut, "omit_min")
        if year:
            out[k]["local"] = local(d, year)
    valid = all(
        out[k][u]["refit"][0] > 0 and out[k][u]["shuffle_worse"] >= 0.95
        for k in ("mexico", "germany")
        for u in ("linear", "quadratic")
    )
    future = all(
        out[k]["local"]["gain"]["interval"][0] > 0 for k in ("year5", "year10")
    )
    return {
        "plan": PLAN,
        "results": out,
        "concurrent": bool(valid),
        "forecast": bool(valid and future),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if sha256((HERE / "TRANSFER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    report = (
        json.dumps(
            clean(
                analyze(
                    load(args.folder, args.download), mexico(args.folder, args.download)
                )
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if args.check:
        if (HERE / "transfer.json").read_text() != report:
            raise SystemExit("Disability transfer mismatch")
        print("Disability transfer matched.")
    else:
        print(report, end="")
