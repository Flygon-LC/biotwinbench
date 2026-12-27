"""Reconstruct primary scores via direct row deletion and augmented least squares."""

import argparse
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from .evaluate import HERE, load
from .sources import fetch, select


def weight(x):
    return np.array([1 / np.count_nonzero(x == i) for i in x]) / len(set(x))


def log_odds(v):
    u = np.clip(v, 0.001, 0.999)
    return np.log(u / (1 - u))


def matrix(a, key, trait):
    h = a.gap / 10
    age = a.age * 0.1 - 7
    cols = [np.ones_like(age)]
    if key != "drift":
        cols.extend([age, log_odds(a.start) + np.log(19), h - 1])
    if key in ("group", "linked"):
        for factor in (1, age):
            cols.extend([(a.group == g) * factor for g in range(len(trait))])
    if key in ("proxy", "linked"):
        cols.extend([trait[a.group], trait[a.group] * age])
    return np.array(cols).T * h[:, None]


def fitted(a, b, k, trait):
    x = matrix(a, k, trait)
    z = matrix(b, k, trait)
    w = weight(a.person)
    y = log_odds(a.end) - log_odds(a.start)

    def fit(p, keep):
        root = np.sqrt(w[keep])
        penalty = np.sqrt(p) * np.eye(x.shape[1])[1:]
        design = np.vstack([x[keep] * root[:, None], penalty])
        target = np.r_[root * y[keep], np.zeros(len(penalty))]
        return np.linalg.lstsq(design, target, rcond=None)[0]

    def score(p):
        errors = np.empty_like(y)
        for i in np.unique(a.person):
            test = a.person == i
            errors[test] = y[test] - x[test] @ fit(p, ~test)
        return w @ np.square(errors)

    p = min([0.001, 0.01, 0.1, 1, 10], key=score)
    return log_odds(b.start) + z @ fit(p, slice(None)), p


def check(folder):
    keys, traits, _, people = load(folder)
    results = json.loads((HERE / "results.json").read_text())
    for i, name in enumerate(["US", "Italy"]):
        a, b = [select(v, keys) for v in (people if not i else people[::-1])]
        report = results[name]
        w = weight(b.person)
        for k in ["drift", "history", "proxy", "group", "linked", "repeat"]:
            pred = log_odds(b.start)
            if k != "repeat":
                pred, p = fitted(a, b, k, traits["uk"])
                if p != report["tuning"][k]:
                    raise ValueError("Tuning mismatch")
            mse = w @ np.square(log_odds(b.end) - pred)
            rmse = 100 * np.sqrt(w @ np.square(b.end - 1 / (1 + np.exp(-pred))))
            np.testing.assert_allclose(
                [mse, rmse],
                [report["loss"][k], report["raw_rmse_percentage_points"][k]],
                atol=5.1e-8,
                rtol=0,
            )
    later = json.loads((HERE / "later.json").read_text())["relaxed"]
    wb = load_workbook(fetch(folder)["later"], read_only=True, data_only=True)
    try:
        sheet = wb.worksheets[0]
        header = next(sheet.iter_rows(min_row=4, max_row=4, values_only=True))
        values = {}
        for row in sheet.iter_rows(min_row=5, values_only=True):
            subject = row[header.index("Sample ID")]
            if subject is None:
                continue
            err = row[header.index("VAF Observed")] - row[header.index("VAF Predicted")]
            values.setdefault(subject, []).append(100 * abs(err))
        person = np.mean([np.mean(v) for v in values.values()])
        overall = np.mean(np.concatenate(list(values.values())))
        np.testing.assert_allclose(
            [person, overall],
            [later["mae"]["paper"], later["published_mae_all_rows"]],
            rtol=0,
            atol=5.1e-8,
        )
    finally:
        wb.close()
    print("All primary penalties, errors and published-table arithmetic verified.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    check(cli.parse_args().folder)
