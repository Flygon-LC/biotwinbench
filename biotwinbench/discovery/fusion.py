"""Synthetic multimodal transfer, reported separately from the discovery score."""

from __future__ import annotations

import argparse
import json
import math
import re
import secrets
from pathlib import Path
from random import Random
from statistics import NormalDist, fmean, pstdev

from .rounds import digest, read, write

IMAGES = ("microscopy", "section", "scan")
CHANNELS = (*IMAGES, "expression", "protein", "chemistry", "wearable")
PROTOCOL = "synthetic-fusion-1"
Z90 = NormalDist().inv_cdf(0.95)


def _frame(channel, signal, rng):
    # Integer rasters. Each acquisition mode has a different spatial signature.
    cx, cy = rng.uniform(2, 5), rng.uniform(2, 5)
    mask = []
    for i in range(8):
        row = []
        for j in range(8):
            if channel == "microscopy":
                glow = 3 if rng.random() < 0.22 else -0.8
            elif channel == "section":
                glow = 1.7 * math.sin((i - cy) * 1.6 + 0.25 * j)
            else:
                glow = 3.8 * math.exp(-((i - cy) ** 2 + (j - cx) ** 2) / 6) - 1
            row.append(str(min(9, max(0, round(4.5 + 1.4 * signal + glow + rng.gauss(0, 0.38))))))
        mask.append("".join(row))
    return mask


def _record(rng, site):
    shifted = site == "C"
    start = [rng.gauss(0, 1.0) + (0.18 if shifted else 0.0) for _ in range(3)]
    drift = [rng.gauss(0, 0.18) for _ in start]
    offset = {"A": -0.15, "B": 0.18, "C": 0.6}[site]
    visits = []
    for t in (0, 1, 3, 4):
        a, b, c = [x + t * dx for x, dx in zip(start, drift)]
        latent = [a, b, c, a - 0.25 * c, b + 0.3 * c, 0.7 * c + 0.2 * a, 0.5 * b - 0.5 * a]
        packet = {}
        invalid = []
        for name, x in zip(CHANNELS, latent):
            if rng.random() < (0.18 if shifted else 0.08):
                packet[name] = None
                continue
            signal = x + rng.gauss(0, 0.36)
            if rng.random() < 0.095:
                signal = -signal + rng.choice((-3.0, 3.0))
                # Some conflicting instruments appear healthy in their log.
                if rng.random() < 0.75:
                    invalid.append(name)
            signal += offset
            if name in IMAGES:
                packet[name] = _frame(name, signal, rng)
            else:
                n = 12 if name == "wearable" else 4
                packet[name] = [
                    round(signal + 0.4 * math.sin(2 * math.pi * j / n) + rng.gauss(0, 0.17), 4)
                    for j in range(n)
                ]
        visits.append(
            {
                "time": t,
                "channels": packet,
                "note": f"Device zero {offset:+.2f}. Exclude {','.join(invalid) or 'none'}.",
            }
        )
    x, y, z = [v + 6 * d for v, d in zip(start, drift)]
    target = round(0.85 * x - 0.8 * y + 0.95 * z + 0.16 * math.tanh(x * y) + rng.gauss(0, 0.48), 6)
    return {"site": site, "device": f"device-{site}", "visits": visits}, target


def make(seed: int):
    """Return an evaluator-held key separately from the participant packet."""
    rng = Random(f"{PROTOCOL}/{seed}")
    public = {
        "protocol": PROTOCOL,
        "prompt": "Forecast each query's continuous synthetic index at time 6. "
        "Fit on sites A and B. Calibration is a separate labeled split of those sites. "
        "Site C and its device appear only in queries. The three imaging channels are "
        "8x8 grayscale decimal rasters. The other channels are artificial arrays of "
        "four readings or twelve wearable ticks. Dates are visit indices. Nulls mean "
        "missing. For the instrument scale take the channel mean, subtract 4.5 and "
        "divide by 1.4 for images only, then subtract the device zero for all channels. "
        "Exclude channels listed in the visit note. Other artifacts can remain. "
        "Submit Gaussian forecasts. Lower mean negative log likelihood is better.",
        "schema": {
            "packet_id": "ID of public packet",
            "forecasts": {
                "<query_id>": {"mean": "finite index, abs <= 1e6", "sd": "standard deviation in [1e-6,1e6]"}
            },
        },
        "train": [],
        "calibration": [],
        "queries": {},
    }
    for split, n in (("train", 192), ("calibration", 64)):
        for i in range(n):
            record, target = _record(rng, "AB"[i % 2])
            public[split].append({**record, "target": target})
    truth = {}
    for i in range(96):
        q = f"case{i:03d}"
        public["queries"][q], truth[q] = _record(rng, "C")
    packet_id = digest(public)
    public["packet_id"] = packet_id
    return public, {"packet_id": packet_id, "outcomes": truth}


def _features(record, channels, *, notes=True, temporal=True):
    features = []
    for name in channels:
        readings = []
        for visit in record["visits"]:
            raw = visit["channels"][name]
            if raw is None:
                continue
            offset = 0.0
            if notes:
                match = re.fullmatch(r"Device zero ([+-]\d+\.\d+)\. Exclude ([a-z,]+)\.", visit["note"])
                if not match:
                    raise ValueError("Invalid note")
                offset = float(match[1])
                if name in match[2].split(","):
                    continue
            if name in IMAGES:
                value = (fmean(int(v) for row in raw for v in row) - 4.5) / 1.4
            else:
                value = fmean(raw)
            readings.append((visit["time"], value - offset))
        if not readings:
            features.extend([0.0] * (3 if temporal else 1))
            continue
        if not temporal:
            features.append(readings[-1][1])
            continue
        center = fmean(t for t, v in readings)
        slope = 0.0
        if len(readings) > 1:
            slope = sum((t - center) * v for t, v in readings) / sum((t - center) ** 2 for t, v in readings)
        features.extend([fmean(v for t, v in readings), slope, len(readings) / 4])
    return features


def predict(public, channels=CHANNELS, *, notes=True, temporal=True):
    """Public-only ridge fit with independent residual scale calibration."""

    def features(r):
        return [1.0, *_features(r, channels, notes=notes, temporal=temporal)]

    train = public["train"]
    rows = [features(r) for r in train]
    cols = list(zip(*rows))
    labels = [r["target"] for r in train]

    def dot(a, b):
        return math.fsum(x * y for x, y in zip(a, b))

    matrix = [
        [dot(u, v) + (1.0 if i == j and i > 0 else 0.0) for j, v in enumerate(cols)] + [dot(u, labels)]
        for i, u in enumerate(cols)
    ]
    # Strictly positive definite with an unpenalized intercept.
    for i in range(len(matrix)):
        matrix[i] = [v / matrix[i][i] for v in matrix[i]]
        for j in range(len(matrix)):
            if i != j:
                matrix[j] = [x - matrix[j][i] * y for x, y in zip(matrix[j], matrix[i])]
    coeff = [row[-1] for row in matrix]

    def location(r):
        return dot(features(r), coeff)

    residuals = [r["target"] - location(r) for r in public["calibration"]]
    scale = max(0.001, pstdev(residuals))
    bias = fmean(residuals)
    return {
        "packet_id": public["packet_id"],
        "forecasts": {q: {"mean": location(r) + bias, "sd": scale} for q, r in public["queries"].items()},
    }


def grade(key, submission):
    if (
        not isinstance(submission, dict)
        or set(submission) != {"packet_id", "forecasts"}
        or key["packet_id"] != submission["packet_id"]
        or not isinstance(submission["forecasts"], dict)
        or submission["forecasts"].keys() != key["outcomes"].keys()
    ):
        raise ValueError("Wrong packet or incomplete forecast set")
    errors, scales, nll, brier = [], [], [], []
    for k, y in key["outcomes"].items():
        f = submission["forecasts"][k]
        if (
            not isinstance(f, dict)
            or set(f) != {"mean", "sd"}
            or any(type(x) not in (int, float) for x in f.values())
            or not abs(f["mean"]) <= 1e6
            or not 1e-6 <= f["sd"] <= 1e6
        ):
            raise ValueError("Expected finite forecasts and positive scale")
        mu, s = f["mean"], f["sd"]
        e = y - mu
        errors.append(e)
        scales.append(s)
        nll.append(0.5 * math.log(2 * math.pi) + math.log(s) + 0.5 * (e / s) ** 2)
        probability = 0.5 * math.erfc(-mu / (math.sqrt(2) * s))
        brier.append((probability - (y > 0)) ** 2)
    return {
        "n": len(errors),
        "rmse": math.sqrt(fmean(e * e for e in errors)),
        "gaussian_nll": fmean(nll),
        "coverage90": fmean(abs(e) <= Z90 * s for e, s in zip(errors, scales)),
        "mean_width90": 2 * Z90 * fmean(scales),
        "positive_brier": fmean(brier),
    }


def check(seeds=(1101, 1102, 1103)):
    methods = {k: {"channels": (k,)} for k in CHANNELS}
    methods.update(fusion={}, ignore_notes={"notes": False}, last_available={"temporal": False})
    rows = []
    for seed in seeds:
        packet, key = make(seed)
        rows.append(
            {
                "seed": seed,
                "packet_id": packet["packet_id"],
                "metrics": {name: grade(key, predict(packet, **params)) for name, params in methods.items()},
            }
        )
    summary = {
        name: {
            m: fmean(row["metrics"][name][m] for row in rows) for m in rows[0]["metrics"][name] if m != "n"
        }
        for name in methods
    }
    return {
        "protocol": PROTOCOL,
        "mode": "synthetic practice only",
        "scored_in_discovery": False,
        "cases_per_method": sum(row["metrics"]["fusion"]["n"] for row in rows),
        "mean_by_seed": summary,
        "runs": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check")
    new = commands.add_parser("new")
    new.add_argument("folder", type=Path)
    score = commands.add_parser("grade")
    score.add_argument("folder", type=Path)
    score.add_argument("submission", type=Path)
    args = parser.parse_args(argv)
    if args.action == "new":
        packet, key = make(secrets.randbits(128))
        args.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        write(args.folder / "packet.json", packet)
        write(args.folder / "private.json", {**key, "checksum": digest(key)})
        result = {"packet_id": packet["packet_id"], "share_only": "packet.json"}
    elif args.action == "grade":
        key = read(args.folder / "private.json")
        checksum = key.pop("checksum", None)
        packet = read(args.folder / "packet.json")
        packet_id = packet.pop("packet_id", None)
        if checksum != digest(key) or digest(packet) != packet_id or packet_id != key["packet_id"]:
            parser.error("Changed evaluator records or mismatched packet")
        result = grade(key, read(args.submission))
    else:
        result = check()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
