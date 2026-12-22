"""Local import and aggregate scoring for approved, anonymized assay summaries."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean, median

from .rounds import encode

TRACK = "assay-holdout-1"
FEATURES = frozenset({"baseline_mean", "baseline_sd", "prior_mean", "prior_sd",
                      "reference_mean", "reference_sd", "coverage_fraction"})


class HoldoutError(ValueError):
    """Validation error safe to show without echoing input values."""


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise HoldoutError("Duplicate JSON field")
    return obj


def _fields(obj, expected):
    if not isinstance(obj, dict) or obj.keys() != set(expected):
        raise HoldoutError("Incorrect or missing fields")


def _fraction(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise HoldoutError("Expected finite normalized number")
    return float(value) or 0.0


def _prepare(table):
    _fields(table, {"approved_aggregates", "rows"})
    if table["approved_aggregates"] is not True or not isinstance(table["rows"], list):
        raise HoldoutError("Expected approved aggregate records")

    groups = {}
    features = None
    seen = set()
    train, test = [], []
    for row in table["rows"]:
        _fields(row, {"group", "split", "x", "response"})
        group, split, x = row["group"], row["split"], row["x"]
        if not isinstance(group, str) or not re.fullmatch(r"g_[0-9a-f]{16}", group):
            raise HoldoutError("Expected an anonymous grouping code")
        if split not in ("train", "test") or groups.setdefault(group, split) != split:
            raise HoldoutError("Invalid split or overlapping groups")
        if not isinstance(x, dict) or not x or not x.keys() <= FEATURES:
            raise HoldoutError("Unsupported public features")
        if features is None:
            features = sorted(x)
        _fields(x, features)
        values = tuple(_fraction(x[k]) for k in features)
        if values in seen:
            raise HoldoutError("Repeated feature vector")
        seen.add(values)
        (train if split == "train" else test).append((values, _fraction(row["response"]), group))

    if any(list(groups.values()).count(s) < 2 for s in ("train", "test")):
        raise HoldoutError("Need at least two independent groups in each split")
    for rows in (train, test):
        # Refuse direct outcome columns even when the copy affects just one split.
        if any(all(x[i] == y for x, y, _ in rows) for i in range(len(features))):
            raise HoldoutError("Feature copies the response")
        rows.sort(key=lambda r: r[0])  # Source ordering may encode hidden outcomes.

    packet = {
        "track": TRACK,
        "instructions": (
            "Predict the normalized aggregate response for each test ID from these data only. "
            "x follows the features list. Return JSON with packet_id and predictions mapping "
            "every test ID to a number in [0,1]. Primary metric is group-balanced MAE."
        ),
        "features": features,
        "train": [{"x": x, "response": y} for x, y, _ in train],
        "test": [{"id": f"q{i:06}", "x": x} for i, (x, _, _) in enumerate(test)],
    }
    packet["packet_id"] = hashlib.sha256(encode(packet)).hexdigest()
    key = {item["id"]: (y, g) for item, (_, y, g) in zip(packet["test"], test, strict=True)}
    return packet, key


def run(table: Path, folder: Path, submission: Path | None = None):
    source = table.read_bytes()
    packet, key = _prepare(json.loads(source, object_pairs_hook=_unique))
    public = folder / "public" / "blind_tasks.json"
    seal = folder / "private" / "table.sha256"
    fingerprint = hashlib.sha256(source).hexdigest()
    encoded = encode(packet) + b"\n"
    if submission is None:
        folder.mkdir(mode=0o700)
        seal.parent.mkdir(mode=0o700)
        public.parent.mkdir(mode=0o700)
        with seal.open("x", encoding="ascii") as f:
            f.write(fingerprint)
        with public.open("xb") as f:
            f.write(encoded)
        return {"packet_id": packet["packet_id"], "test_rows": len(key)}

    if seal.read_text(encoding="ascii") != fingerprint or public.read_bytes() != encoded:
        raise HoldoutError("Changed private table or packet")
    answer = json.loads(submission.read_bytes(), object_pairs_hook=_unique)
    _fields(answer, {"packet_id", "predictions"})
    if answer["packet_id"] != packet["packet_id"]:
        raise HoldoutError("Wrong packet")
    pred = answer["predictions"]
    _fields(pred, key)
    baseline = median(row["response"] for row in packet["train"])
    errors = {}
    for item, (target, group) in key.items():
        errors.setdefault(group, []).append((abs(_fraction(pred[item]) - target), abs(baseline - target)))

    def macro(fn):
        return fmean(fmean(fn(a, b) for a, b in rows) for rows in errors.values())

    return {
        "packet_id": packet["packet_id"], "test_rows": len(key),
        "mae": macro(lambda e, _: e), "rmse": math.sqrt(macro(lambda e, _: e * e)),
        "median_baseline_mae": macro(lambda _, b: b),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("export", "score"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--table", type=Path, required=True)
        cmd.add_argument("--round", type=Path, required=True)
        if action == "score":
            cmd.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run(args.table, args.round, getattr(args, "submission", None))
    except HoldoutError as exc:
        parser.error(str(exc))
    except FileExistsError:
        parser.error("Export requires a new round directory")
    except (OSError, ValueError, RecursionError):
        parser.error("Check file paths and JSON syntax against spec/holdout.md")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
