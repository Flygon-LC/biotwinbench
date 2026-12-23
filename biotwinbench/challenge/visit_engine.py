"""Offline scoring of development-only next-visit blends."""

import json
import math
from pathlib import Path
from statistics import fmean

LIMIT = 8192
CHANNELS = ("grip", "lean", "fat")
METHODS = {
    "reference": "Repeat last reading",
    "original": "Original simulator",
    "combined": "Combined simulator",
    "level": "Last reading ridge",
    "local": "Local ridge",
    "ridge": "Joint ridge",
    "calibrated": "Calibrated simulator",
    "neutral": "No age drift from simulator",
}


def single(packet, method):
    return {
        "packet_id": packet["packet_id"],
        "hypothesis": "Single method " + method,
        "weights": {c: [int(k == method) for k in METHODS] for c in CHANNELS},
    }


def validate(packet, answer):
    if (
        not isinstance(answer, dict)
        or set(answer) != {"packet_id", "hypothesis", "weights"}
        or answer["packet_id"] != packet["packet_id"]
    ):
        raise ValueError("Incorrect packet or fields")
    h = answer["hypothesis"]
    if not isinstance(h, str) or not h.strip() or len(h) > 1500:
        raise ValueError("Explain the method in 1–1500 characters")
    h.encode("utf-8")
    w = answer["weights"]
    if not isinstance(w, dict) or set(w) != set(CHANNELS):
        raise ValueError("Supply a blend for each outcome")
    for row in w.values():
        if (
            not isinstance(row, list)
            or len(row) != len(METHODS)
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in row)
            or abs(math.fsum(row) - 1) > 1e-9
        ):
            raise ValueError("Expected nonnegative weights summing to one")


def evaluate(packet, answer, target=None):
    validate(packet, answer)
    moments = packet["development"] if target is None else target
    parts, errors = {}, {}
    for key in CHANNELS:
        m = moments[key]
        w = answer["weights"][key]
        mean = m["mean"]
        second = m["second"]
        raw = max(
            0,
            math.fsum(
                x * y * second[i][j] for i, x in enumerate(w) for j, y in enumerate(w)
            ),
        )
        bias = math.fsum(x * y for x, y in zip(w, mean, strict=True))
        var = max(0, raw - bias * bias)
        b = second[0][0]
        bv = b - mean[0] ** 2
        if min(b, bv) <= 0:
            raise ValueError("Degenerate no-change errors")
        parts[key] = round(25 * b / (b + raw) + 75 * bv / (bv + var), 6)
        errors[key] = round(math.sqrt(raw), 6)
    return {"visit": round(fmean(parts.values()), 6), "parts": parts, "rmse": errors}


def cumulative(previous, visit):
    if previous is None or visit is None:
        return None
    return round((9 * previous + visit) / 10, 6)


if __name__ == "__main__":

    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError("Duplicate key")
        return dict(items)

    raw = Path("answer.json").read_bytes()
    if len(raw) > LIMIT:
        raise ValueError("Too many bytes")
    packet = json.loads(Path("packet.json").read_bytes())
    print(
        "Development only",
        evaluate(packet, json.loads(raw.decode(), object_pairs_hook=unique)),
    )
