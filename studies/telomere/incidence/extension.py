"""Test a fixed 11-site calibration on seven further cancer types as one block."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_incidence import predict
from biotwinbench.simulators.telomere_population import exact, spearman
from studies.telomere.populations.evaluate import clean

from .sources import SITES, panels

HERE = Path(__file__).parent
PLAN = "d78be57a1a0b90c645a0f176a7c28d66f30ee66ec0372c6503135a49d00a7c24"
SOLID = {
    "Brain": 191.1,
    "Oesophageal": 150,
    "Melanoma": 172.11,
    "Sarcoma": 170.2,
    "Small intestine": 159.2,
    "Testicular": 187.2,
    "Uterus": 182,
}
BLOOD = {"Leukaemia": 204}
PAIRS = [
    ("US", "UK", "PGS"),
    ("UK", "US", "MR"),
    ("MR", "US", "UK"),
    ("PGS", "UK", "US"),
    ("PGS", "MR", None),
] + [(s, t, None) for t in ("PGS", "residual", "EUR") for s in ("MR", "UK")]


def errors(y, p):
    loss = {k: (y - v) ** 2 for k, v in p.items()}
    contrasts = {
        "mean": ("source", "mean"),
        "zero": ("source", "zero"),
        "adjusted": ("both", "adjusted"),
    }
    if "increment" in p:
        contrasts["extra"] = ("increment", "alternative")
    out = {}
    for key, (model, ctrl) in contrasts.items():
        a, b = loss[model], loss[ctrl]
        out[key] = 100 * (1 - a.mean() / b.mean())
    return out


def report(data, source, target, secondary, sites, train=SITES):
    groups, slopes = predict(data, source, target, train, sites, secondary)
    y = np.array([data[target][k][0] for k in sites])
    x = np.array([data[source][k][0] for k in sites])
    pred = groups["main"]
    score = {label: errors(y, p) for label, p in groups.items()}
    out = {"rho": spearman(x, y), "tail": exact(x, y), "slopes": slopes, "gain": score}
    out["mse"] = {k: np.mean((v - y) ** 2) for k, v in pred.items()}
    out["centered_mse"] = {k: np.var(v - y) for k, v in pred.items()}
    out["heldout"] = {
        k: dict(observed=y[j], **{name: v[j] for name, v in pred.items()})
        for j, k in enumerate(sites)
    }
    deletion = {}
    for i, k in enumerate(sites):
        keep = np.arange(len(y)) != i
        deletion[k] = errors(y[keep], {j: v[keep] for j, v in pred.items()})
    out["omit_test"] = deletion
    out["omit_train"] = {
        k: errors(
            y,
            predict(
                data, source, target, [s for s in train if s != k], sites, secondary
            )[0]["main"],
        )
        for k in train
    }
    w = np.random.default_rng(511).multinomial(
        len(y), np.full(len(y), 1 / len(y)), 10000
    )
    loss = {k: w @ (y - v) ** 2 for k, v in pred.items()}
    comparisons = {"mean": ("source", "mean"), "adjusted": ("both", "adjusted")}
    if secondary:
        comparisons["extra"] = ("increment", "alternative")
    out["ranges"] = {
        k: np.quantile(100 * (1 - loss[a] / loss[b]), [0.025, 0.975]).tolist()
        for k, (a, b) in comparisons.items()
    }
    out["pass"] = bool(
        out["tail"]["tail"] < 0.025
        and min(slopes["source"], slopes["both"]) > 0
        and all(
            score["main"][k] > 5
            and min(
                min(t[k] for t in score.values()),
                out["ranges"][k][0],
                min(t[k] for t in deletion.values()),
                min(t[k] for t in out["omit_train"].values()),
            )
            > 0
            for k in ("mean", "adjusted")
        )
    )
    return out


def run(folder, download):
    if sha256((HERE / "EXTENSION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    raw = panels(folder, download, SOLID | BLOOD)
    alt = panels(folder, False, dict(SOLID, Brain=191.11, Melanoma=172.1))
    result = {"plan": PLAN, "train": SITES}
    for name, data, sites in [
        ("main", raw, sorted(SOLID)),
        ("alternative", alt, sorted(SOLID)),
        ("omit_sarcoma", raw, sorted(set(SOLID) - {"Sarcoma"})),
        ("including_blood", raw, sorted(SOLID | BLOOD)),
    ]:
        result[name] = {
            s + " to " + t: report(data, s, t, other, sites) for s, t, other in PAIRS
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "extension.json"
    if args.check:
        if text != path.read_text():
            raise SystemExit("Extension mismatch")
        print("Held-out cancer types reproduced.")
    else:
        path.write_text(text)
