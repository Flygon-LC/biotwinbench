"""A frozen Costa Rican two-marker model applied to NHANES III."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_crossing import train

from .evaluate import draw, gain, interval, summary, tidy
from .later import subset
from .sources import activity, load, verify


def parse_labs(row):
    crp = row[1666:1671].strip()
    creat = row[1783:1787].strip()
    if crp in ("", "88888") or creat in ("", "8888"):
        return None
    c, k = float(crp), float(creat)
    if not (0.21 <= c <= 25.2 and 0.3 <= k <= 13.9):
        raise ValueError("unexpected lab code")
    return 10 * c, k


def cohort(folder):
    with (folder / "lab.dat").open(encoding="latin1") as stream:
        labs = {int(row[:5]): parse_labs(row) for row in stream}
    outcomes = {}
    for line in (folder / "NHANES_III_MORT_2019_PUBLIC.dat").read_text().splitlines():
        if line[14] != "1" or not line[45:48].strip().isdigit():
            continue
        dead = line[15] == "1"
        months = int(line[45:48])
        if dead or months >= 60:
            outcomes[int(line[:6])] = dead and months <= 60
    rows = []
    with (folder / "adult.dat").open(encoding="latin1") as stream:
        for r in stream:
            i = int(r[:5])
            if i not in outcomes or not labs.get(i):
                continue
            age = int(r[17:19])
            if age < 61 or float(r[60:69].strip() or "0") <= 0:
                continue
            ever = r[2280]
            now = r[2284]
            if not (ever == "2" or (ever == "1" and now in ("1", "2"))):
                continue
            if r[1450] not in "12345" or any(a not in "1234" for a in r[1803:1805]):
                continue
            rows.append(
                [
                    age,
                    r[14] == "1",
                    now == "2",
                    now == "1",
                    int(r[1450]),
                    *(activity(int(a), False, us=True) for a in r[1803:1805]),
                    *labs[i],
                    1,
                    1,
                    outcomes[i],
                    int(r[43:45]),
                    int(r[42]),
                ]
            )
    return np.array(rows, float)


def refits(cr):
    models = {}
    for mode in ["plain", "rich", "boost", "product"]:
        for suffix, cols in [("", ()), ("C", (7,)), ("K", (8,)), ("CK", (7, 8))]:
            if mode == "product" and suffix != "CK":
                continue
            model, h = train(
                subset(cr[:, :11], cols), cr[:, 11], "FB" if cols else "F", mode
            )
            models[mode + suffix] = (model, cols, h)
    return models


def test(d, models):
    x = d[:, :11]
    y = d[:, 11]
    rng = np.random.default_rng(9231)
    idx = draw(d, 2000, rng)
    metrics = {}
    errors = {}
    rep = {}
    for k, (model, cols, _) in models.items():
        p = model.risk(subset(x, cols))
        metrics[k] = summary(y, p)
        loss = (p - y) ** 2
        errors[k] = loss.mean()
        rep[k] = np.array([loss[i].mean() for i in idx])

    def contrast(a, bs):
        best = min(bs, key=errors.get)
        return {
            "control": best,
            "gain": gain(errors[a], errors[best]),
            "interval": interval(gain(rep[a], np.min([rep[b] for b in bs], axis=0))),
        }

    checks = {}
    for mode in ["plain", "rich", "boost"]:
        checks[mode] = contrast(mode + "CK", [mode + "C", mode + "K"])
        checks[mode + "Base"] = contrast(mode + "CK", [mode])
    for mode in ["rich", "boost"]:
        checks["product-" + mode] = contrast("productCK", [mode + "CK"])
    groups = x[:, 0] // 5 * 2 + x[:, 1]
    bins = [np.flatnonzero(groups == i) for i in np.unique(groups)]
    shuffles = {}
    for j, name in [(7, "C"), (8, "K")]:
        scores = []
        for _ in range(999):
            z = x.copy()
            for ids in bins:
                z[ids, j] = x[rng.permutation(ids), j]
            scores.append(np.mean((models["plainCK"][0].risk(z) - y) ** 2))
        shuffles[name] = int(np.sum(np.array(scores) > errors["plainCK"]))
    return {
        "n": len(x),
        "events": int(y.sum()),
        "strata": len(np.unique(d[:, 12])),
        "floor": float(np.mean(x[:, 7] == 2.1)),
        "metrics": metrics,
        "comparisons": checks,
        "beaten": shuffles,
    }


def evaluate(folder, download):
    _, c, _ = load(folder, download)
    verify(folder, download, "earlier_inputs.json")
    models = refits(c[c[:, 0] < 85])
    raw = cohort(folder)
    adjusted = raw.copy()
    adjusted[:, 8] = 0.960 * raw[:, 8] - 0.184
    return {
        "tuning": {k: h for k, (_, _, h) in models.items()},
        "main": test(adjusted[adjusted[:, 0] < 80], models),
        "all": test(adjusted, models),
        "raw": test(raw[raw[:, 0] < 80], models),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = Path(__file__).with_name("earlier.json")
    output = (
        json.dumps(
            tidy(evaluate(args.folder, args.download)), allow_nan=False, indent=2
        )
        + "\n"
    )
    if args.check:
        if output != path.read_text():
            raise SystemExit("earlier results differ")
        print("Earlier survey matched.")
    else:
        path.write_text(output)
