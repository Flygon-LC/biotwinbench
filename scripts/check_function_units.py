"""Check full-sample function scores and omit one test survey unit at a time."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from biotwinbench.challenge import function_score
from scripts import build_function as source


def _omissions(directory, task, clock, hashes, weights, rows):
    """Train once, then recompute errors and outcome variance on retained people."""
    import numpy as np

    (_, a), (_, b) = source.PANELS[task]
    train, _ = source.read(directory, task, a, hashes)
    test, _ = source.read(directory, task, b, hashes)
    if not train.index.intersection(test.index).empty:
        raise ValueError("Overlapping survey cycle identifiers")
    _, (z, y), scale = source.transform(train, test, task, clock)
    w = np.array([weights[key][task] for key in rows])
    squared = (scale * (z[:, :1] - z[:, 1:] @ w.T)) ** 2

    def metrics(keep):
        variance = np.var(y[keep])
        if not variance > 0:
            raise ValueError(f"Degenerate outcome for {task}")
        mse = squared[keep].mean(axis=0)
        return np.sqrt(mse), 1 - mse / variance

    keep = np.ones(len(test), dtype=bool)
    rmses, r2s = metrics(keep)
    for key, rmse, r2 in zip(rows, rmses, r2s, strict=True):
        expected = rows[key]["by_task"][task]
        if (
            len(y) != expected["n"]
            or not math.isclose(rmse, expected["rmse"], rel_tol=0, abs_tol=1e-8)
            or not math.isclose(r2, expected["r2"], rel_tol=0, abs_tol=1e-8)
        ):
            raise ValueError(f"Full-sample metrics differ for {key} on {task}")

    for positions in test.groupby(["SDMVSTRA", "SDMVPSU"]).indices.values():
        keep[positions] = False
        _, r2s = metrics(keep)
        keep[positions] = True
        scores = {}
        for key, r2 in zip(rows, r2s, strict=True):
            by_task = rows[key]["by_task"]
            mean = fmean(
                r2 if name == task else by_task[name]["r2"]
                for name in function_score.TASKS
            )
            scores[key] = 100 * max(0.0, mean)
        yield scores


def _range(values):
    return {"min": round(min(values), 8), "max": round(max(values), 8)}


def _summarize(runs, entrants):
    controls = function_score.CONTROLS
    leaders = [max(r[k] for k in entrants) for r in runs]
    references = [max(r[k] for k in controls) for r in runs]
    summary = {"omissions": len(runs), "entries": {}, "controls": {}}
    for key in [*entrants, *controls]:
        scores = [r[key] for r in runs]
        gains = [r[key] - r["base"] for r in runs]
        stats = {
            "score": _range(scores),
            "minus_base": _range(gains),
            "above_base": sum(g > 0 for g in gains),
        }
        if key in controls:
            summary["controls"][key] = stats
        else:
            stats["leads"] = sum(s == best for s, best in zip(scores, leaders))
            stats["above_best_control"] = sum(
                s > best for s, best in zip(scores, references)
            )
            summary["entries"][key] = stats
    if len(entrants) >= 2:
        gaps = [r[entrants[0]] - r[entrants[1]] for r in runs]
        summary["winner_minus_runner_up"] = {
            **_range(gaps),
            "positive": sum(g > 0 for g in gaps),
            "tied": sum(g == 0 for g in gaps),
            "negative": sum(g < 0 for g in gaps),
        }
    return summary


def check(directory, archive):
    hashes = json.loads((archive / "sources.json").read_bytes())
    packet = json.loads((archive / "packet.json").read_bytes())
    results = json.loads((archive / "results.json").read_bytes())
    rows = {r["id"]: r for r in results["entries"] + results["controls"]}
    entrants = [r["id"] for r in results["entries"]]
    entrants.sort(key=lambda k: (-rows[k]["score"], k))
    weights = function_score.controls(packet["development"])
    if (
        not entrants
        or len(rows) != len(entrants) + len(weights)
        or {r["id"] for r in results["controls"]} != set(weights)
    ):
        raise ValueError("Expected ranked entries and all four distinct controls")
    for key in entrants:
        raw = (archive / "submissions" / f"{key}.json").read_bytes()
        weights[key] = function_score.parse(raw, packet["packet_id"])

    clocks = source.clocks()
    by_task = {}
    all_runs = []
    for task in function_score.TASKS:
        runs = list(_omissions(directory, task, clocks[task], hashes, weights, rows))
        by_task[task] = _summarize(runs, entrants)
        all_runs.extend(runs)
    return {
        "scope": (
            "Omit one masked test survey unit in one task. Keep training and the "
            "other tasks fixed. Leads include ties among entrants. Comparisons "
            "with controls are strict and use the best control in each omission. "
            "The ranges describe overlapping samples, without confidence limits."
        ),
        "winner": entrants[0],
        "runner_up": entrants[1] if len(entrants) >= 2 else None,
        "by_task": by_task,
        "total": _summarize(all_runs, entrants),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.archive), indent=2, allow_nan=False))
