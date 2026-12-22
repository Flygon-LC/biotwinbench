"""Live numeric negative controls specific to OntogenyBench."""

from __future__ import annotations

import csv
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from statistics import median

from .grader import grade_task
from .simulators import development_engine as model


def numbers(data):
    if isinstance(data, dict):
        for x in data.values():
            yield from numbers(x)
    elif isinstance(data, list):
        for x in data:
            yield from numbers(x)
    elif type(data) in (int, float):
        yield data
    elif isinstance(data, str):
        try:
            yield float(Fraction(data))
        except (ValueError, ZeroDivisionError):
            pass


def replay_matches(tasks):
    """Compare every scalar result (excluding run metadata) to every scored target."""
    for name in model.list_builtin_protocols():
        outputs = list(numbers(model.run_development_experiment(name)["result"]))
        for task in tasks:
            g = task["gold"]
            for key, v in g["values"].items():
                tol = g["abs_tol"].get(key, g["default_abs_tol"])
                if any(abs(x - v) <= tol for x in outputs):
                    yield task["id"], f"Engine default {name} matches {key}"


def additive(n, p, t):
    """Remove the interaction from the actual combined endpoint via A+B-baseline.

    Single interventions use the disclosed equations on the same public inputs.
    No scored arm or fitted constant is used to obtain the three predictions.
    """
    if n == 21:
        rows = {int(x["day"]): [float(x[k]) for k in ("G", "Qm", "Qf", "delta")] for x in t["supply"]}

        def response(i, j):
            # Time-varying conductance and time-varying perfusion/drive.
            supply = {
                d: [v[0] if i else rows[84][0], *(v if j else rows[84])[1:]] for d, v in rows.items()
            }
            return math.fsum(model.growth(supply)[266][1:3])

        key = "d266_M"
    elif n == 23:
        series = {int(x["day"]): float(x["mass"]) for x in t["drive"]}

        def response(i, j):
            mass = series if i else dict.fromkeys(series, series[224])
            return model.delivery(mass, p["lag"] if j else (1.0, 0.0, 0.0))[1][266]

        key = "birth266"
    elif n == 24:
        edges = [(int(x["i"]), int(x["j"])) for x in t["graph"]]
        T = model.polarity(p["cells"], edges)[6][0]
        S = model.villi(T, p["K"])[10][1]
        marks = [model.imprint(p["imprints"][a]) for a in "mp"]
        bits = []
        for a in "mp":
            events = sorted((e for e in t["events"] if e["parent"] == a), key=lambda e: int(e["seq"]))
            rows = model.route(
                p["markers"], [tuple(int(e[k]) for k in ("cut", "i", "j")) for e in events]
            )
            bits.append(rows[p[a + "_slot"]][4])

        def response(i, j):
            # Change the maternal and paternal bits individually from ab toward ba.
            pair = bits[i], bits[1 - j]
            *_, birth, free, labor, N = model.linked_arm(pair, marks, S, p["flows"], p["lag"])
            return N / birth[280]

        key = "ba_mean"
    else:
        return {}
    return {key: response(1, 0) + response(0, 1) - response(0, 0)}


def steady(n, p, t, values):
    """Fixed-point substitutions or a common plateau for nonstationary outputs."""
    if n == 3:
        # Drive-free calcium pump and ATP at equilibrium.
        lo, hi = 0.0, 1.0
        for _ in range(64):
            c = (lo + hi) / 2
            k = 0.8 * (1 + model.hill(c, 0.3))
            a = (k - 0.35 * 0.02 * (1 - c)) / (k + 0.1)
            if 2 * a * c / (0.2 + c) > 0.02 * (1 - c):
                lo = c
            else:
                hi = c
        return dict(C_h1=c, C_h2=c, C=c)
    if n == 6:
        return {a + "_M": 0 for a in ("eight", "morula")}
    if n == 9:
        cells = sorted(t["cells"], key=lambda x: int(x["node"]))
        adj = [[] for _ in cells]
        for x in t["edges"]:
            if x["arm"] == "base":
                i, j = int(x["i"]), int(x["j"])
                adj[i].append(j)
                adj[j].append(i)
        y = [0.1] * len(cells)
        for _ in range(100):
            y = [
                e / (e + 0.3 + 0.32 * math.fsum(y[j] for j in adj[i]))
                for i, e in enumerate(0.9 * float(x["exposure"]) for x in cells)
            ]
        te = math.fsum(float(x["weight"]) * model.hill(v, 0.45) for x, v in zip(cells, y))
        return {"base_3_TE": te, "base_6_TE": te}
    if n == 10:
        return {"early_4_U": 0, "early_12_U": 0}
    if n == 12:
        return {"t5_C": 0, "t10_C": 0}
    if n == 13:
        # At a stationary field exposure would accumulate at a constant rate.
        return {
            "relay_exposure_t8": 8 * values["relay_sum_A"],
            "relay_exposure_t16": 16 * values["relay_sum_A"],
        }
    if n == 15:
        return {f"central_{i}_open": 0 for i in p["observe"]}
    if n == 16:
        return {
            "slow_coherence8": values["slow_coherence16"],
            "fast_coherence8": values["fast_coherence16"],
        }
    if n == 17:
        return {"t5_T": values["t12_T"], "t5_A": values["t12_A"]}
    if n == 21:
        out = {}
        for row in t["supply"]:
            d = int(row["day"]) + 1
            if d in (140, 210, 266):
                out[f"d{d}_X"] = float(row["delta"]) / (
                    1.25 * math.fsum(1 / float(row[k]) for k in ("G", "Qm", "Qf"))
                )
        return out
    if n == 23:
        return {f"birth{d}": 1 for d in (252, 266, 280)}
    if n == 24:
        return {f"{a}_birth266": 1 for a in ("ab", "ba")}
    return {}


# Only declared passthroughs and discrete categories shared with input alphabets.
# Exact bits, integer draws and small generation labels are not protected secrets.
_LITERAL_OVERLAP = {
    "ont_01": r"(?:[mp]_bit|pb[12]_|sperm[0-3]_)\d",
    "ont_04": r"activation|cleavage|[mp]_X",
    "ont_05": r"(?:fixed|shift)_(?:arrested|cross_gen)",
    "ont_11": r"equal",  # An odd number of descendants precludes an exact tie.
    "ont_14": r"(?:original|swapped)_reserve",
    "ont_24": r"(?:ab|ba)_(?:[mp]_bit|dose)",
}


def inputs_for(task, folder):
    p, t = {}, {}
    for rel in task["data_files"]:
        path = folder / rel
        with path.open(encoding="utf8") as f:
            if path.suffix == ".tsv":
                t[path.stem[3:]] = list(csv.DictReader(f, delimiter="\t"))
            else:
                p = json.load(f)["parameters"]
    literals = [
        float(s)
        for s in re.findall(r"(?<![\w.])-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?(?!\w)", task["prompt"])
    ]
    return p, t, [*numbers(p), *literals]


def literal_matches(task, literals):
    g = task["gold"]
    allowed = _LITERAL_OVERLAP.get(task["id"], r"(?!)")
    for k, x in g["values"].items():
        if re.fullmatch(allowed, k):
            continue
        if any(abs(x - v) <= g["abs_tol"].get(k, g["default_abs_tol"]) for v in literals):
            yield task["id"], f"Prompt or parameter directly supplies {k}"


def probes(task, p, t, literals):
    n = int(task["id"][-2:])
    v = task["gold"]["values"]
    inputs = [*numbers(t), *literals]
    # Even a hindsight choice of the closest literal per key should fail.
    yield "copy an input", {k: min(inputs, key=lambda x: abs(x - w)) for k, w in v.items()}
    for label, x in (
        ("zero", 0),
        ("median", median(inputs)),
        ("midpoint", (max(inputs) + min(inputs)) / 2),
        ("first", inputs[0]),
        ("last", inputs[-1]),
    ):
        yield label, dict.fromkeys(v, x)
    if task["task_type"] == "ode_conservation":
        patch = steady(n, p, t, v)
        if not patch or not patch.keys() <= v.keys():
            raise ValueError("missing time-course control")
        yield "steady state", patch
    if n in (21, 23, 24):
        yield "additive extrapolation", additive(n, p, t)


def probe(suite, folder: Path, examples):
    failures = list(replay_matches(suite["tasks"]))
    for task in suite["tasks"]:
        tid = task["id"]
        answer = examples[tid]
        if not grade_task(task, answer).passed:
            failures.append((tid, "positive control failed"))
        p, t, literals = inputs_for(task, folder)
        failures.extend(literal_matches(task, literals))
        for name, patch in probes(task, p, t, literals):
            test = dict(answer, values={**answer["values"], **patch})
            if grade_task(task, test).passed:
                failures.append((tid, f"{name} passed"))
    return failures
