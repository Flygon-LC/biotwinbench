"""Standalone Inquiry 5 preflight. Safe to give contestants this file alone."""

import argparse
import hashlib
import json
from pathlib import Path

SYMBOLS = range(3)
TESTS = 6
HORIZON = 48
FIELDS = {"model", "tests", "forecast"}


class TestFormatError(ValueError):
    """The device is well formed but the test or forecast arrays are invalid."""


def word(values, lo, hi):
    return (
        isinstance(values, list)
        and lo <= len(values) <= hi
        and all(type(a) is int and a in SYMBOLS for a in values)
    )


def _bits(values, length):
    return (
        isinstance(values, list)
        and len(values) == length
        and all(type(b) is int and b in (0, 1) for b in values)
    )


def validate(action, states):
    """Check representation only, without reading any experimental outcomes."""
    if not isinstance(action, dict) or set(action) != FIELDS:
        raise ValueError("Expected exactly model, tests and forecast")
    model = action["model"]
    if not isinstance(model, dict) or set(model) != {"bits", "next"}:
        raise ValueError("Expected model with exactly bits and next")
    if not _bits(model["bits"], states):
        raise ValueError(f"Expected {states} integer display bits for this episode")
    rows = model["next"]
    if not isinstance(rows, list) or len(rows) != states:
        raise ValueError(f"Expected {states} transition rows for this episode")
    for i, row in enumerate(rows):
        if not (
            isinstance(row, list)
            and len(row) == 3
            and all(type(j) is int and 0 <= j < states for j in row)
        ):
            raise ValueError(
                f"Expected three destinations in 0..{states - 1} at model.next[{i}]"
            )
    tests, forecast = action["tests"], action["forecast"]
    if not (
        isinstance(tests, list)
        and len(tests) == TESTS
        and all(word(w, HORIZON, HORIZON) for w in tests)
        and isinstance(forecast, list)
        and len(forecast) == TESTS
        and all(_bits(y, HORIZON) for y in forecast)
    ):
        raise TestFormatError(
            "Expected six tests of 48 commands and six forecasts of 48 integer bits"
        )


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def preflight(packet, action):
    if not isinstance(packet, dict) or packet.get("track") != "inquiry-5":
        raise ValueError("Expected an Inquiry 5 packet")
    data = packet.copy()
    claimed = data.pop("packet_id", None)
    raw = json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if hashlib.sha256(raw.encode()).hexdigest() != claimed:
        raise ValueError("Packet ID mismatch")
    states = data.get("states")
    if type(states) is not int or not 9 <= states <= 12:
        raise ValueError("Invalid state count")
    validate(action, states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    try:
        preflight(
            *(
                json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_unique)
                for p in (args.packet, args.submission)
            )
        )
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print("Valid format only. No experiment, score or submission.")


if __name__ == "__main__":
    main()
