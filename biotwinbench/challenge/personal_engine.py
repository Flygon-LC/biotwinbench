"""Predict individual changes with development-only priors and refittable links."""

import json
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from .transfer_engine import mse, points, solve
else:
    from transfer_engine import mse, points, solve

WEIGHTS = {"physical": 40, "lung": 30, "trial": 30}
LIMIT = 32768


def starter(packet):
    models = {}
    for key, panel in packet["panels"].items():
        n = len(panel["features"])
        models[key] = [
            {"penalty": [1.0] * n, "prior": [0.0] * n, "shift": 0.0, "width": 1.28}
            for _ in panel["targets"]
        ]
    return {
        "packet_id": packet["packet_id"],
        "hypothesis": "Ridge with unit penalty.",
        "models": models,
    }


def validate(packet, answer):
    def check(obj, shape, kind=None):
        if isinstance(shape, dict):
            if type(obj) is not dict or obj.keys() != shape.keys():
                raise ValueError("Unexpected or missing keys")
            for name in obj:
                check(obj[name], shape[name], name)
        elif isinstance(shape, list):
            if type(obj) is not list or len(obj) != len(shape):
                raise ValueError("Unexpected dimensions")
            for val, default in zip(obj, shape, strict=True):
                check(val, default, kind)
        elif type(shape) is str:
            if type(obj) is not str or not obj.strip() or len(obj) > 1500:
                raise ValueError("Expected a nonempty short string")
            obj.encode("utf-8")
        else:
            low, high = {
                "penalty": (0.01, 1000),
                "prior": (-2, 2),
                "shift": (-2, 2),
                "width": (0.1, 5),
            }[kind]
            if type(obj) not in (float, int) or not low <= obj <= high:
                raise ValueError(f"{kind} must be finite and in [{low}, {high}]")

    check(answer, starter(packet))
    if answer["packet_id"] != packet["packet_id"]:
        raise ValueError("Wrong packet")


def indices(panel, j, mode):
    """Drop entire blocks before fitting. Index zero is the intercept."""
    name = panel["targets"][j].split(":")[-1]

    def keep(label):
        block, channel = label.split(":")
        if mode == "local":
            return block == "demo" or (block in ("level", "change") and channel == name)
        if mode == "grip":
            return label in ("demo:age", "level:grip")
        if mode == "restricted":
            return block not in ("marker", "markerChange", "original", "combined")
        return True

    return [0] + [i for i, label in enumerate(panel["features"], 1) if keep(label)]


def fit(panel, rules, mode="full"):
    """Rows map [1, standardized inputs, scaled changes] to prediction minus truth."""
    m = panel["moment"]
    start = len(panel["features"]) + 1
    rows = []
    for j, rule in enumerate(rules):
        y = start + j
        v = [0.0] * len(m)
        v[y] = -1.0
        if mode == "drift":
            v[0] = m[0][y]
        elif mode != "reference":
            keep = indices(panel, j, mode)
            a = [
                [
                    m[i][k] + (rule["penalty"][i - 1] if i == k and i else 0)
                    for k in keep
                ]
                for i in keep
            ]
            b = [
                m[i][y] + (rule["penalty"][i - 1] * rule["prior"][i - 1] if i else 0)
                for i in keep
            ]
            for index, value in zip(keep, solve(a, b), strict=True):
                v[index] = value
            v[0] += rule["shift"]
        rows.append(v)
    return rows


def losses(m, row):
    raw = mse(m, row)
    bias = math.fsum(x * y for x, y in zip(m[0], row, strict=True))
    return raw, max(0.0, raw - bias * bias)


def summarize(pairs, baseline):
    absolute, individual = zip(
        *[
            (points(b[0], r[0]), points(b[1], r[1]))
            for r, b in zip(pairs, baseline, strict=True)
        ],
        strict=True,
    )
    return {
        k: round(v, 6)
        for k, v in {
            "absolute": fmean(absolute),
            "individual": fmean(individual),
            "score": 0.25 * fmean(absolute) + 0.75 * fmean(individual),
        }.items()
    }


def weighted(parts):
    return round(math.fsum(parts[k] * w for k, w in WEIGHTS.items()) / 100, 6)


def evaluate(packet, answer, target=None, mode="full"):
    validate(packet, answer)
    details = {}
    for k, panel in packet["panels"].items():
        rules = answer["models"][k]
        m = panel["moment"] if target is None else target[k]
        rows = fit(panel, rules, mode)
        pairs = [losses(m, v) for v in rows]
        baseline = [losses(m, v) for v in fit(panel, rules, "reference")]
        details[k] = summarize(pairs, baseline) | {
            "rmse": [
                round(math.sqrt(v[0]) * s, 6)
                for v, s in zip(pairs, panel["units"], strict=True)
            ]
        }
    parts = {k: v["score"] for k, v in details.items()}
    return {"score": weighted(parts), "parts": parts, "details": details}


if __name__ == "__main__":

    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError("Duplicate JSON key")
        return dict(items)

    data = Path("answer.json").read_bytes()
    if len(data) > LIMIT:
        raise ValueError("Submission too large")
    packet = json.loads(Path("packet.json").read_bytes())
    answer = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    for variant in ("full", "local", "restricted"):
        print("Development only", variant, evaluate(packet, answer, mode=variant))
