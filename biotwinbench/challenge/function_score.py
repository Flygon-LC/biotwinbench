"""Public scoring rules for the human function transfer round. Standard library only."""

import json
import math
from pathlib import Path
from statistics import fmean

TASKS = ("knee", "lung", "grip")
MARKERS = (
    "albumin",
    "hemoglobin",
    "rdw",
    "platelets",
    "lymphocytes",
    "neutrophils",
    "monocytes",
)
CONTROLS = {
    "base": "Body measures",
    "blood": "Blood only",
    "age": "Blood × age",
    "tissue": "Blood × tissue state",
}


def features(task):
    names = MARKERS + (("telomere",) if task == "knee" else ())
    return [p + k for p in ("", "age_", "tissue_") for k in names]


def parse(raw, packet_id):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate key")
        return dict(items)

    if len(raw) > 16384:
        raise ValueError("Answer too long")
    try:
        answer = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("Bad encoding or nesting") from exc
    if (
        not isinstance(answer, dict)
        or set(answer) != {"packet_id", "hypothesis", "weights"}
        or answer["packet_id"] != packet_id
    ):
        raise ValueError("Expected packet_id, hypothesis and weights")
    h = answer["hypothesis"]
    if not isinstance(h, str) or not h.strip() or len(h) > 1500:
        raise ValueError("Expected a short hypothesis")
    h.encode("utf-8")
    w = answer["weights"]
    if not isinstance(w, dict) or set(w) != set(TASKS):
        raise ValueError("Provide all three function models")
    for task, values in w.items():
        if not isinstance(values, list) or len(values) != len(features(task)):
            raise ValueError(f"Bad coefficient count for {task}")
        if not all(type(x) in (float, int) and -0.5 <= x <= 0.5 for x in values):
            raise ValueError("Coefficients must be finite numbers in [-0.5,0.5]")
    return w


def evaluate(weights, panels):
    by_task = {}
    for key in TASKS:
        panel = panels[key]
        c = panel["cross"]
        v = [1.0, *(-x for x in weights[key])]
        mse = math.fsum(
            x * y * c[i][j] for i, x in enumerate(v) for j, y in enumerate(v)
        )
        rmse = panel["scale"] * math.sqrt(mse)
        sd = panel["sd"]
        by_task[key] = {
            "n": panel["n"],
            "rmse": rmse,
            "sd": sd,
            "r2": 1 - (rmse / sd) ** 2,
        }
    return {
        "score": 100 * max(0.0, fmean(b["r2"] for b in by_task.values())),
        "by_task": by_task,
    }


def ridge(panel, indices):
    """Solve the selected normal equations with 0.15 diagonal shrinkage."""
    c = panel["cross"]
    ix = [i + 1 for i in indices]
    a = [[c[i][j] + (0.15 if i == j else 0.0) for j in ix] + [c[i][0]] for i in ix]
    for k, row in enumerate(a):
        pivot = row[k]
        a[k] = [v / pivot for v in row]
        for j, other in enumerate(a):
            if j != k:
                a[j] = [x - other[k] * y for x, y in zip(other, a[k], strict=True)]
    result = [0.0] * (len(c) - 1)
    for i, row in zip(indices, a, strict=True):
        result[i] = row[-1]
    return result


def controls(development):
    result = {k: {} for k in CONTROLS}
    for task in TASKS:
        n = len(features(task)) // 3
        for key, groups in (
            ("base", ()),
            ("blood", (0,)),
            ("age", (0, 1)),
            ("tissue", (0, 2)),
        ):
            ix = [k * n + i for k in groups for i in range(n)]
            result[key][task] = ridge(development[task], ix)
    return result


if __name__ == "__main__":
    packet = json.loads(Path("packet.json").read_bytes())
    weights = parse(Path("answer.json").read_bytes(), packet["packet_id"])
    print(json.dumps(evaluate(weights, packet["development"]), indent=2))
