"""Shared train-only estimator and aggregate scorer for BioTwinBench 2.1."""

import json
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from .aging_math import compile_expr
else:
    from aging_math import compile_expr

NAMES = ("n", "p", "own", "age", "extra", "binary", "r", "base", "redundancy", "noise")
DEFAULT = {"penalty": 0.25, "prior": 0, "retain": 1}


def compile_policy(packet, answer):
    if (
        not isinstance(answer, dict)
        or set(answer) != {"packet_id", "hypothesis", "rules"}
        or answer["packet_id"] != packet["packet_id"]
        or not isinstance(answer["hypothesis"], str)
        or not 1 <= len(answer["hypothesis"].strip()) <= 1500
        or not isinstance(answer["rules"], dict)
        or answer["rules"].keys() != packet["panels"].keys()
    ):
        raise ValueError("Expected the packet ID, hypothesis and one rule per panel")
    functions = {}
    for slug, rule in answer["rules"].items():
        if not isinstance(rule, dict) or rule.keys() != DEFAULT.keys():
            raise ValueError("Each rule needs penalty, prior and retain")
        functions[slug] = {key: compile_expr(expr, NAMES) for key, expr in rule.items()}
    return functions


def solve(a, b):
    # Positive ridge penalties make this covariance system positive definite.
    m = [row[:] + [v] for row, v in zip(a, b, strict=True)]
    for i, row in enumerate(m):
        if row[i] <= 0:
            raise ValueError("Invalid covariance")
        pivot = row[i]
        row[:] = [x / pivot for x in row]
        for j, other in enumerate(m):
            if j != i:
                other[:] = [x - other[i] * y for x, y in zip(other, row)]
    return [row[-1] for row in m]


def fit(panel, fold, j, rule, include=True):
    """Use training moments only. Retain is applied after solving the joint system."""
    cols = panel["clinical"] + (panel["extra"] if include else [])
    c, n = fold["train"], fold["n"]
    p = len(cols)
    k = len(panel["clinical"]) + len(panel["extra"]) + j
    binary = panel["binary"]
    a = [row[:p] for row in c[:p]]
    b = [row[k] for row in c[:p]]
    factors = []
    for i, col in enumerate(cols):
        env = {
            "n": n,
            "p": p,
            "own": int(not binary and i == j),
            "age": int(col in ("age", "ageattx")),
            "binary": int(binary),
            "extra": int(i >= len(panel["clinical"])),
            "r": b[i],
            "base": 0 if binary else c[j][k],
            "redundancy": max(abs(c[i][h]) for h in range(p) if h != i),
            "noise": 1 / math.sqrt(n),
        }
        penalty, prior, retain = (
            rule[name](env) for name in ("penalty", "prior", "retain")
        )
        if not (0.001 <= penalty <= 1000 and -2 <= prior <= 2 and 0 <= retain <= 2):
            raise ValueError("Coefficient rule outside allowed bounds")
        a[i][i] += penalty
        b[i] += penalty * prior
        factors.append(retain)
    return [v * u for v, u in zip(solve(a, b), factors)]


def weights(panel, fold, j, rule, include=True):
    p = len(panel["clinical"]) + len(panel["extra"])
    if rule in ("persistence", "mean"):
        bias = (
            -fold["mean"][j] / fold["sd"][j]
            if rule == "persistence" and not panel["binary"]
            else 0
        )
        return [bias] + [0.0] * p
    w = fit(panel, fold, j, rule, include)
    return [0.0] + w + [0.0] * (p - len(w))


def errors(panel, folds, rule, include=True):
    """Pooled squared errors in original units. The last block holds the standardized targets."""
    totals = [0.0] * len(panel["targets"])
    for fold in folds:
        for j in range(len(totals)):
            w = weights(panel, fold, j, rule, include)
            coef = w + [-float(i == j) for i in range(len(totals))]
            q = math.fsum(
                a * b * v
                for a, row in zip(coef, fold["test"], strict=True)
                for b, v in zip(coef, row, strict=True)
            )
            if not math.isfinite(q) or q < -1e-9:
                raise ValueError("Invalid loss")
            totals[j] += fold["held"] * max(0, q) * fold["sd"][j] ** 2
    return [v / sum(f["held"] for f in folds) for v in totals]


def score(packet, moments, rules, include=True):
    ref = {name: compile_expr(v, NAMES) for name, v in DEFAULT.items()}
    parts, diagnostic = {}, {}
    for slug, panel in packet["panels"].items():
        folds = moments[slug]
        reference = errors(panel, folds, ref, False)
        loss = errors(panel, folds, rules[slug], include)
        parts[slug] = round(
            fmean(100 * b / (b + m) for b, m in zip(reference, loss)), 6
        )
        diagnostic[slug] = {
            key: round(math.sqrt(m), 8) for key, m in zip(panel["targets"], loss)
        }
    return round(fmean(parts.values()), 6), parts, diagnostic


def check(packet, answer):
    """Exercise the actual fitting path on fictitious, independent target columns."""
    rules = compile_policy(packet, answer)
    for slug, panel in packet["panels"].items():
        p = len(panel["clinical"]) + len(panel["extra"])
        d = p + len(panel["targets"])
        for corr in (-0.35, 0, 0.25):
            matrix = [[float(i == j) for j in range(d)] for i in range(d)]
            for j in range(d - p):
                matrix[p + j][j] = matrix[j][p + j] = corr
            fold = {"train": matrix, "n": 4 * panel["count"] // 5}
            for j in range(d - p):
                for include in (True, False):
                    fit(panel, fold, j, rules[slug], include)


if __name__ == "__main__":
    path = Path("answer.json")
    if path.stat().st_size > 8192:
        raise ValueError("Answer exceeds 8192 bytes")
    check(json.loads(Path("packet.json").read_bytes()), json.loads(path.read_bytes()))
    print("Toy checks passed. Real-fold validity and held-out scores are unknown.")
