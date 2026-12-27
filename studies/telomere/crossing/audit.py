"""Reproduce every plain logistic loss with an independent solver and feature construction."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .earlier import cohort
from .sources import load, usa, verify

HERE = Path(__file__).parent


def check(source, target, saved, key, labs, function):
    def design(d):
        a = (d[:, 0].clip(max=85) - 73) * 0.1
        out = [a, a * a, d[:, 1], d[:, 1] * a, d[:, 2], d[:, 3]]
        if function:
            out.extend(d[:, 4:7].T)
        for j in labs:
            out.append(np.log(d[:, j].clip(*np.quantile(source[:, j], [0.01, 0.99]))))
        return np.stack(out, axis=1)

    train = design(source)
    x = design(target)
    center = train.mean(0)
    scale = train.std(0)
    reg = LogisticRegression(
        alpha=(len(train) * saved["tuning"][key]), solver="newton-cholesky", tol=1e-11
    )
    reg.fit((train - center) / scale, source[:, 11])
    pred = reg.predict_proba((x - center) / scale)[:, 1]
    mse = np.mean((pred - target[:, 11]) ** 2)
    if abs(mse - saved["metrics"][key]["brier"]) > 6e-8:
        raise ValueError("audit disagreement " + key)


def audit(folder):
    us, cr, _ = load(folder)
    us = us[us[:, 0] < 85]
    cr = cr[cr[:, 0] < 85]
    main = json.loads((HERE / "results.json").read_text())
    for source, target, name in [(us, cr, "Costa Rica"), (cr, us, "United States")]:
        for sub in ("", "F", "B", "T", "FB", "FT", "BT", "FBT"):
            labs = ([7, 8, 9] if "B" in sub else []) + ([10] if "T" in sub else [])
            check(source, target, main[name], "plain" + sub, labs, "F" in sub)
    for name in ("later", "earlier"):
        verify(folder, False, name + "_inputs.json")
        doc = json.loads((HERE / (name + ".json")).read_text())
        if name == "later":
            targets = {
                str(y): np.array(list(usa(folder, y)), float)
                for y in range(2003, 2011, 2)
            }
        else:
            z = cohort(folder)
            z[:, 8] = 0.96 * z[:, 8] - 0.184
            targets = {"main": z}
        for k, t in targets.items():
            for key in doc[k]["metrics"]:
                if key.startswith("plain"):
                    check(
                        cr,
                        t[t[:, 0] < 80],
                        {"metrics": doc[k]["metrics"], "tuning": doc["tuning"]},
                        key,
                        [7 + i for i, l in enumerate("CKG") if l in key],
                        True,
                    )
    print(
        "Independent logistic solver matched initial and survey-specific Brier errors."
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
