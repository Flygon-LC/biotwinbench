"""Exploratory donor omissions and an independent linear solver for fixed-map checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_endmap import end_forecasts, gain
from studies.telomere.inheritance.evaluate import clean

from .sources import ARMS, HERE, TABLES, read_table
from .transfer import load


def ols(features, y, labels):
    # Independent implementation using augmented least squares in each fold.
    out = np.zeros(len(y))

    def cdf(ref, t):
        z = np.sort(ref)
        return (np.searchsorted(z, t, "left") + np.searchsorted(z, t, "right")) / (
            2 * len(z)
        )

    penalties = np.logspace(-4, 2, 7)

    def fit(tr, te, lambdas):
        means = features[tr].mean(axis=0)
        dev = features[tr].std(axis=0)
        X = (features - means) / np.where(dev > 1e-12, dev, 1)
        response = np.r_[cdf(y[tr], y[tr]) - 0.5, np.zeros(X.shape[1])]
        return np.array(
            [
                0.5
                + X[te]
                @ np.linalg.lstsq(
                    np.vstack([X[tr], np.eye(X.shape[1]) * np.sqrt(len(tr) * lam)]),
                    response,
                    rcond=None,
                )[0]
                for lam in lambdas
            ]
        ).clip(0, 1)

    for label in set(labels):
        dev = np.where(labels != label)[0]
        e = np.zeros(len(penalties))
        for k in set(labels[dev]):
            tr = dev[labels[dev] != k]
            te = dev[labels[dev] == k]
            e += ((fit(tr, te, penalties) - cdf(y[tr], y[te])) ** 2).sum(1)
        out[labels == label] = fit(
            dev, np.where(labels == label)[0], [penalties[e.argmin()]]
        )[0]
    return out


def study(directory):
    anatomy, ranks, ids, sets = load(directory)
    archive = json.loads((HERE / "transfer.json").read_text())["results"]
    for k, (y, mask) in sets.items():
        labels = ids[mask] // 2
        ref = np.array([row[-1] for row in archive[k]["display"]])
        if not np.allclose(ols(anatomy[mask], y[mask], labels), ref, rtol=0, atol=1e-7):
            raise ValueError("Independent solver discrepancy")
    data = {}
    for label, file in zip(("fibroblast", "ipsc"), TABLES, strict=True):
        donor = read_table(directory / file)
        a = np.log([[z[ARMS[i]][1] for i in ids] for z in donor.values()])
        drops = []
        wins = []
        for j in range(len(a)):
            target, pred = end_forecasts(
                anatomy, ranks, np.delete(a, j, axis=0).mean(0), ids
            )
            drops.append(
                [
                    gain((target - pred["fixed"]) ** 2, (target - pred[k]) ** 2)
                    for k in ("anatomy", "anatomy_quadratic")
                ]
            )
            t, p = end_forecasts(anatomy, ranks, a[j], ids)
            wins.append(
                [
                    gain((t - p["fixed"]) ** 2, (t - p[k]) ** 2)
                    for k in ("anatomy", "anatomy_quadratic")
                ]
            )
        data[label] = {
            "drop_range": np.array([np.min(drops, 0), np.max(drops, 0)]).T.tolist(),
            "individual_wins": (np.asarray(wins) > 0).sum(0).tolist(),
            "individual_median_gain": np.median(wins, axis=0).tolist(),
        }
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    body = json.dumps(clean(study(opt.directory)), indent=2, allow_nan=False) + "\n"
    dest = HERE / "robust.json"
    if opt.check:
        if dest.read_text() != body:
            raise SystemExit("Robustness results changed")
        print("Donor sensitivity and second solver match.")
    else:
        dest.write_text(body)
