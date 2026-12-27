"""Verify all new study inputs, score the fixed comparisons and replay stability checks."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_transfer import DonorEnsemble, RelativeForecast

from ..report import compare
from ..sources import sturm
from . import data
from .evaluate import run, summary, transfer, windows

ARCHIVE = Path(__file__).with_name("results.json")


def paired(d, k):
    a, b = d["linked"], d[k]
    diff = [v - b["by_line"][line] for line, v in a["by_line"].items()]
    return {
        "gain_percent": 100 * (1 - a["mse"] / b["mse"]),
        "wins": int(np.sum(np.array(diff) < 0)),
        "worst_omission": float(max((sum(diff) - v) / (len(diff) - 1) for v in diff))
        if len(diff) > 1
        else None,
    }


def ablate(model, lines):
    results = {}
    for line, series in lines.items():
        for a, b, c in windows(series):
            y = np.log(c[1] / b[1])
            flat = [a[:3], b[:3].copy()]
            flat[1][2] = a[2]
            pred = model.log_changes(flat, 2)["linked"]
            results.setdefault("flat", {}).setdefault(line, []).append(pred - y)
            # Average squared error over donors substituting their own measured growth.
            peers = []
            for name, v in lines.items():
                if name == line:
                    continue
                for i, j in itertools.pairwise(v):
                    if i[0] == a[0] and j[0] == b[0]:
                        pred = model.log_changes(
                            [[a[0], a[1], i[2]], [b[0], b[1], j[2]]], 2
                        )["linked"]
                        peers.append((pred - y) ** 2)
            if peers:
                results.setdefault("peer", {}).setdefault(line, []).append(
                    np.sqrt(np.mean(peers))
                )
                actual = model.log_changes([a[:3], b[:3]], 2)["linked"]
                results.setdefault("own_paired", {}).setdefault(line, []).append(
                    actual - y
                )
    return summary(results)


def old_study(model, series):
    errors = {}
    for i, s in enumerate(series):
        if s["part"] != "1":
            continue
        rows = [
            (v["p"], v["assays"][0], v["assays"][2])
            for v in s["visits"]
            if (v["assays"][0] or 0) > 0 and (v["assays"][2] or 0) > 0
        ]
        for a, b, c in zip(rows, rows[1:], rows[2:]):
            if max(b[0] - a[0], c[0] - b[0]) > 4:
                continue
            for k, pred in model.log_changes([a, b], c[0] - b[0]).items():
                errors.setdefault(k, {}).setdefault((s["line"], i), []).append(
                    pred - np.log(c[1] / b[1])
                )
    out = {}
    for k, values in errors.items():
        lines = sorted({l for l, _ in values})
        by = {
            line: np.mean(
                [np.mean(np.square(v)) for (l, _), v in values.items() if l == line]
            )
            for line in lines
        }
        out[k] = {
            "n": sum(map(len, values.values())),
            "mse": np.mean(list(by.values())),
            "by_line": by,
        }
    return out


def jitter(model, folder):
    rng = np.random.default_rng(251225)
    tables = {"Kim17": [], "Legzdina": [], "Kim18_mean": []}
    counts = data.mutation_counts(folder)
    for _ in range(1000):

        def noise(y, limit=2):
            return np.array(y, float) + rng.uniform(-limit, limit, np.shape(y))

        for name, s in zip(
            tables,
            [data.kim17(counts, noise), data.legzdina(noise), data.kim18(noise)],
            strict=True,
        ):
            d = transfer(model, s)
            d.update(ablate(model, s))
            tables[name].append(
                {
                    k: d["linked"]["mse"] - d[k]["mse"]
                    for k in ("local", "flat", "repeat", "drift", "smooth")
                }
            )
    return {
        name: {
            k: {
                "wins": sum(int(row[k] < 0) for row in arr),
                "difference_quantiles": np.quantile(
                    [row[k] for row in arr], [0.025, 0.5, 0.975]
                ).tolist(),
            }
            for k in arr[0]
        }
        for name, arr in tables.items()
    }


def report(folder, download=False):
    d = run(folder, download)
    series = sturm(folder)
    model = RelativeForecast.fit(series)
    cohorts = data.observations(folder / "next")
    d["part1"] = old_study(model, sturm(folder, True))
    d["parameters"] = {
        "drift": model.drift,
        "local": [*model.local.offset, *model.local.matrix[:, 0]],
        "linked": [*model.linked.offset, *model.linked.matrix[:, 0]],
    }
    d["robustness"] = {}
    ensemble = DonorEnsemble.fit(series)
    reduced = ensemble.members
    d["ensemble"] = {
        name: transfer(ensemble, lines)
        for name, lines in cohorts.items()
        if name != "Ardana"
    }
    # Mennan Figure 1C, WJ only. Figure 1A pooled rates cannot be assigned to donors.
    wj = {}
    for name, x, y, z in [("1", 11.6, 7.4, 6.1), ("5", 8.0, 6.8, 6.1)]:
        for key, change in model.log_changes([[3, x], [6, y]], 3).items():
            wj.setdefault(key, {})[name] = [change - np.log(z / y)]
    d["Mennan"] = summary(wj)
    d["omit_order"] = sorted({s["line"] for s in series})
    for name, lines in cohorts.items():
        if name == "Ardana":
            continue
        scores = d["telomere"][name]
        scores.update(ablate(model, lines))
        d["robustness"][name] = {
            "against": {
                k: paired(scores, k)
                for k in ("local", "flat", "repeat", "midpoint", "drift", "smooth")
            },
            "omit_training_gain": [
                paired(transfer(m, lines), "local")["gain_percent"] for m in reduced
            ],
        }
    d["digitization"] = jitter(model, folder / "next")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = report(args.folder, args.download)
    if args.check:
        compare(output, json.loads(ARCHIVE.read_text()))
        print("Matched the telomere transfer archive")
    else:
        print(json.dumps(output, allow_nan=False, indent=2))
