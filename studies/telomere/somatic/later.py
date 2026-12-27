"""Two earlier measurements and an audit against published phase-six forecasts."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit

from biotwinbench.simulators.telomere_somatic import History, Transfer, Weights, odds

from .alignment import validate
from .evaluate import HERE, N, bounds, clean
from .sources import association, fetch, records

MODELS = ("drift", "history", "group", "linked", "serial", "serial_linked")


def history(people, keys, lo=0.01):
    out = []
    for i, variants in enumerate(people):
        for (gene, *_), v in variants.items():
            dates = sorted(v)
            if len(dates) < 3 or gene not in keys:
                continue
            past, start, end = dates[0], dates[1], dates[-1]
            if start - past < 0.8 or not lo <= v[start][0] <= 0.2:
                continue
            out.append(
                [
                    i,
                    start,
                    end - start,
                    keys.index(gene),
                    v[start][0],
                    v[end][0],
                    v[past][0],
                    start - past,
                ]
            )
    return History(*map(np.asarray, zip(*out, strict=True)))


def trend(b):
    return odds(b.start) + (odds(b.start) - odds(b.past)) * b.gap / b.elapsed


def relative(loss):
    return {
        k: 100 * (1 - loss["serial_linked"] / loss[k])
        for k in loss
        if k != "serial_linked"
    }


def compare(a, b, trait, repeat=True):
    t = Transfer(a, b, trait)
    p, tune = t.predict(models=MODELS)
    p["trend"] = trend(b)
    out = {
        "n": [t.train.n, t.target.n],
        "variants": [len(a.end), len(b.end)],
        "tuning": tune,
    }
    for raw, name in [(False, "odds"), (True, "fraction")]:
        loss = t.scores(p, raw=raw)
        out[name] = {"loss": loss, "gain": relative(loss)}
    if repeat:
        rng = np.random.default_rng(7905)
        sims = [[], []]
        for i in range(N):
            pred = t.predict(t.train.draw(rng), models=MODELS)[0]
            pred["trend"] = p["trend"]
            wt = t.target.draw(rng)
            for raw in [0, 1]:
                sims[raw].append(relative(t.scores(pred, wt, raw=bool(raw))))
        out["odds"]["bounds"] = bounds(sims[0])
        out["fraction"]["bounds"] = bounds(sims[1])
    return out


def raw(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        r = list(book.worksheets[0].values)
    finally:
        book.close()
    return [
        dict(zip(r[3], v, strict=False))
        for v in r[4:]
        if len(v) > 3 and v[2] is not None
    ]


def holdout(files, keys, strict):
    prior = raw(files["sardinia"])
    last = raw(files["later"])
    ids = sorted({r["Sample ID"] for r in last})
    if len(last) != 15 or len(ids) != 11 or any(r["Study Phase"] != 6 for r in last):
        raise ValueError("Unexpected holdout")
    labels = ["Sample ID", "Chromosome", "Gene", "WT", "MT"]
    if strict:
        labels.append("Protein")

    def key(r):
        return tuple(r[k] for k in labels)

    earlier = defaultdict(list)
    for r in prior:
        if r["Sample ID"] in ids:
            earlier[key(r)].append(r)
    keep = [r for r in prior if r["Sample ID"] not in ids]
    if not keep or any(r["Study Phase"] >= 6 for r in prior):
        raise ValueError("Phase leakage")
    if len(set(map(key, last))) != len(last):
        raise ValueError("Ambiguous follow-up")
    output = []
    published = []
    linear = []
    exact = 0
    for r in last:
        linked = sorted(earlier[key(r)], key=lambda v: v["Age"])
        if not linked or (strict and not r["Protein"]):
            continue
        if (
            len({v["Start"] for v in linked}) != 1
            or len(linked) < 2
            or len({v["Age"] for v in linked}) != len(linked)
        ):
            raise ValueError("Ambiguous earlier readings")
        if len({v["Protein"] for v in linked}) != 1:
            raise ValueError("Changing label")
        exact += int(linked[-1]["Start"] == r["Start"])
        past, start = linked[-2:]
        g = r["Gene"]
        if g == "DNMT3A":
            g = "DNMT3A_R882" if "R882" in str(start["Protein"]) else "DNMT3A_other"
        output.append(
            [
                ids.index(r["Sample ID"]),
                start["Age"],
                r["Age"] - start["Age"],
                keys.index(g),
                start["VAF"],
                r["VAF Observed"],
                past["VAF"],
                start["Age"] - past["Age"],
            ]
        )
        published.append(r["VAF Predicted"])
        age = np.array([v["Age"] - r["Age"] for v in linked])
        y = odds([v["VAF"] for v in linked])
        linear.append(
            expit(np.linalg.lstsq(np.c_[np.ones(len(age)), age], y, rcond=None)[0][0])
        )
    b = History(*map(np.asarray, zip(*output, strict=True)))
    return (
        b,
        {
            "paper": np.array(published),
            "line": np.array(linear),
            "trend": expit(trend(b)),
        },
        exact,
        ids,
        last,
    )


def phase6(files, people, keys, trait, strict):
    b, pred, exact, ids, last = holdout(files, keys, strict)
    # Re-read in the same order as the main parser, excluding everyone in Table 4.
    order = list(dict.fromkeys(v["Sample ID"] for v in raw(files["sardinia"])))
    if len(order) != len(people[0]) or not set(ids) <= set(order):
        raise ValueError("Missing holdout")
    train = [p for k, p in zip(order, people[0], strict=True) if k not in ids]
    targets = Weights(b)
    sizes = {}
    for name, cohort in [("Italy", train), ("US", people[1])]:
        a = history(cohort, keys)
        t = Transfer(a, b, trait)
        sizes[name] = t.train.n
        est = t.predict(models=MODELS)[0]
        for k, v in est.items():
            pred["repeat" if k == "repeat" else name + "_" + k] = expit(v)
    errs = {k: 100 * np.abs(v - b.end) for k, v in pred.items()}

    def scores(w):
        return {k: w @ v for k, v in errs.items()}

    def gaps(w):
        s = scores(w)
        return {
            name + "_vs_" + ctrl: s[ctrl] - s[name]
            for name in ["Italy_serial_linked", "US_serial_linked", "paper", "line"]
            for ctrl in ["paper", "repeat", "line", "Italy_serial", "US_serial"]
            if name != ctrl
        }

    rng = np.random.default_rng(360)
    sims = [gaps(targets.get(targets.draw(rng))) for _ in range(N)]
    jack = [gaps(targets.get(1 - x)) for x in np.eye(targets.n)]
    return {
        "people": targets.n,
        "variants": len(b.end),
        "exact_coordinates": exact,
        "training_people": sizes,
        "mae": scores(targets.get()),
        "gains": gaps(targets.get()),
        "bounds": bounds(sims),
        "deletion": {
            k: [min(z[k] for z in jack), max(z[k] for z in jack)] for k in jack[0]
        },
        "published_mae_all_rows": 100
        * np.mean([abs(r["VAF Observed"] - r["VAF Predicted"]) for r in last]),
    }


def run(folder):
    f = fetch(folder)
    keys, traits, _ = association(f["association"])
    p = [records(f[k], k == "whi") for k in ["sardinia", "whi"]]
    result = {"plan": sha256((HERE / "LATER.md").read_bytes()).hexdigest()}
    for rev, label in enumerate(["US", "Italy"]):
        result[label] = {}
        for lo in [0.01, 0.005, 0.02]:
            a, b = [history(v, keys, lo) for v in (p[::-1] if rev else p)]
            result[label][str(lo)] = compare(a, b, traits["uk"], lo == 0.01)
    result["coordinate_check"] = validate(raw(f["sardinia"]), raw(f["later"]), f)
    for k in ["strict", "relaxed"]:
        result[k] = phase6(f, p, keys, traits["uk"], k == "strict")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    s = (
        json.dumps(clean(run(args.folder)), sort_keys=True, allow_nan=False, indent=2)
        + "\n"
    )
    f = HERE / "later.json"
    if args.check:
        if f.read_text() != s:
            raise ValueError("Later-visit replay mismatch")
        print("Serial tests match.")
    else:
        f.write_text(s)
