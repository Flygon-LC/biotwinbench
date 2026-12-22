"""Optional high-dimensional fictional dynamics challenge, independent of scoring v1."""
from __future__ import annotations

import argparse
import json
from math import exp, tanh
from pathlib import Path
from random import Random
import secrets
from statistics import fmean

from .rounds import digest, read, write

VERSION = "highdim-1"
GROUPS = 10
CUTOFF = 9
HORIZONS = (10, 20, 30)
NODES = 2048


def _means(state):
    return [sum(group) / len(group) for group in state]


def _advance(state, lagged, forcing, drift, network, response, active):
    """One synchronous transition. Neighbors use last year's values."""
    result = []
    for g, values in enumerate(state):
        upstream = lagged[network[g]]
        drive = forcing[g] - .014 * tanh(4 * (.62 - upstream))
        if active:
            drive += response[g] * (.5 + upstream)
        # Node effects, ring diffusion, delayed inter-group edges and saturation.
        result.append([min(1., max(0., x + .13*(values[j-1]-x) + drive + drift[g][j]
                                    + .018*(.55-x))) for j, x in enumerate(values)])
    return result


def _world(rng, size, network, response, mode):
    hidden = rng.uniform(-1., 1.) + (.5 if mode == "test" else 0.)
    assigned = int(rng.random() < 1 / (1 + exp(-3.5 * hidden)))
    starts = [rng.uniform(.54, .89) + .025 * hidden for _ in range(GROUPS)]
    state = [[rng.uniform(s - .06, s + .06) for _ in range(g, size, GROUPS)]
             for g, s in enumerate(starts)]
    drift = [[rng.uniform(-.005, .005) for _ in group] for group in state]
    rate = [rng.uniform(-.009, -.002) + .003 * hidden for _ in starts]
    lag = rng.randint(3, 6)
    # Exogenous forcing is identical across potential outcomes for one twin.
    forces = [[v + rng.gauss(0., .002) for v in rate]
              for _ in range(CUTOFF + max(HORIZONS))]
    annual = [_means(state)]
    observed = []
    for t in range(CUTOFF + 1):
        if t % 3 == 0:
            observations = []
            for g, group in enumerate(state):
                for i in rng.sample(range(len(group)), 5):
                    observations.append([GROUPS*i + g, round(group[i] + rng.gauss(0., .025), 6)])
            observed.append([t, observations])
        if t < CUTOFF:
            state = _advance(state, annual[max(0, t-lag)], forces[t], drift, network, response, False)
            annual.append(_means(state))

    def follow(arm):
        trajectory = annual.copy()
        current = state
        result = []
        for h in range(1, max(HORIZONS)+1):
            t = CUTOFF + h - 1
            current = _advance(current, trajectory[t-lag], forces[t], drift, network,
                               response, arm and h > lag)
            trajectory.append(_means(current))
            if h in HORIZONS:
                result.extend(round(v, 7) for v in trajectory[-1])
        return result

    row = {"history": observed}
    if mode == "observational":
        row.update(assigned=assigned, factual=follow(assigned))
    else:
        base, shift = follow(False), follow(True)
        outcomes = {"control": base, "difference": [round(y-x, 7) for x, y in zip(base, shift)]}
        if mode == "test":
            return row, outcomes
        row.update(outcomes)
    return row


def generate(seed, size=NODES):
    if type(seed) is not int or type(size) is not int or size < 100:
        raise ValueError("expected integer seed and at least 100 nodes")
    rng = Random(seed)
    cycle = rng.sample(range(GROUPS), GROUPS)
    network = [cycle[cycle.index(g)-1] for g in range(GROUPS)]
    response = [rng.uniform(.004, .014) * (-1 if i % 2 else 1) for i in cycle]

    def draw(mode):
        return _world(rng, size, network, response, mode)

    public = dict(protocol=VERSION, nodes=size, groups=GROUPS, cutoff=CUTOFF,
                  horizons=list(HORIZONS), prompt=(
                      "Forecast fictional coupled systems. History gives [year, [[node, noisy "
                      "reading], ...]] with group = node modulo 10. One hidden trait affects "
                      "observational assignment and future drift. Calibration twins share history "
                      "and exogenous noise across arms. Test twins shift the trait distribution "
                      "upward. A delayed abstract forcing starts only after cutoff. Predict true "
                      "mean state under control and signed forced-minus-control difference. "
                      "Flatten by horizon then group 0..9, matching paired calibration. Submit "
                      "{packet_id, predictions:{twin_id:{control:[...], difference:[...]}}}. "
                      "Numeric ranges are [0,1] and [-1,1], respectively. Use the public packet only."),
                  observational=[draw("observational") for _ in range(12)],
                  paired=[draw("paired") for _ in range(8)], test={})
    key = {}
    for i in range(8):
        token = f"T{i:02d}"
        public["test"][token], key[token] = draw("test")
    public["packet_id"] = digest(public)
    return public, key


def baseline(packet, persistence=False, observational=False):
    def current(row):
        readings = row["history"][-1][1]
        return [fmean(y for k, y in readings if k % GROUPS == g)
                for g in range(GROUPS)] * len(HORIZONS)

    residuals = []
    for row in packet["paired"]:
        residuals.append([y-x for y, x in zip(row["control"], current(row))])
    trend = list(map(fmean, zip(*residuals)))
    effect = list(map(fmean, zip(*(r["difference"] for r in packet["paired"]))))
    if observational:
        # Deliberately naive contrast. Hidden common causes bias this comparison.
        arms = [[row["factual"] for row in packet["observational"] if row["assigned"] == arm]
                for arm in (0, 1)]
        if all(arms):
            effect = [fmean(y) - fmean(x) for x, y in zip(zip(*arms[0]), zip(*arms[1]))]
        else:
            effect = [0.] * len(effect)
    predictions = {}
    for token, row in packet["test"].items():
        control = [max(0., min(1., x + (0 if persistence else d)))
                   for x, d in zip(current(row), trend)]
        predictions[token] = dict(control=control, difference=[0.]*len(control) if persistence else effect)
    return dict(packet_id=packet["packet_id"], predictions=predictions)


def score(packet, key, submitted):
    if submitted.get("packet_id") != packet["packet_id"]:
        raise ValueError("wrong packet")
    rows = submitted.get("predictions")
    if not isinstance(rows, dict) or rows.keys() != key.keys():
        raise ValueError("incomplete prediction set")
    for row in rows.values():
        if not isinstance(row, dict) or set(row) != {"control", "difference"}:
            raise ValueError("expected both arms")
    controls = {"persistence": baseline(packet, persistence=True)["predictions"],
                "paired_trend": baseline(packet)["predictions"],
                "observational": baseline(packet, observational=True)["predictions"]}
    out = {}
    for axis in ("control", "difference"):
        lower = 0. if axis == "control" else -1.
        for token, row in rows.items():
            v = row[axis]
            if (not isinstance(v, list) or len(v) != len(key[token][axis])
                    or any(type(z) not in (int, float) or not lower <= z <= 1. for z in v)):
                raise ValueError(f"invalid {axis} vector")

        def error(predictions):
            return fmean(abs(a-b) for token in key
                         for a, b in zip(predictions[token][axis], key[token][axis]))

        candidate = error(rows)
        comparison = {name: error(pred) for name, pred in controls.items()}
        out[axis] = dict(candidate_mae=candidate, baseline_mae=comparison,
                         skill_vs_paired_trend=1-candidate/comparison["paired_trend"]
                         if comparison["paired_trend"] else None)
    return dict(protocol=VERSION, packet_id=packet["packet_id"], test_twins=len(rows),
                submission_sha256=digest(submitted), metrics=out)


def new(folder, seed=None):
    packet, key = generate(seed if seed is not None else secrets.randbits(128))
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    (folder / "public").mkdir()
    (folder / "private").mkdir(mode=0o700)
    write(folder / "public/packet.json", packet)
    write(folder / "private/key.json", dict(labels=key, checksum=digest(key),
                                           packet_id=packet["packet_id"], practice=seed is not None))
    return dict(packet_id=packet["packet_id"], practice=seed is not None)


def grade(folder, submission):
    packet = read(folder / "public/packet.json")
    key = read(folder / "private/key.json")
    if (packet["packet_id"] != key["packet_id"] or
            digest({k: v for k, v in packet.items() if k != "packet_id"}) != packet["packet_id"]
            or digest(key["labels"]) != key["checksum"]):
        raise ValueError("changed challenge")
    result = score(packet, key["labels"], submission)
    if not key["practice"]:
        path = folder / "private/submission.json"
        if not path.exists():
            write(path, submission)
        elif digest(read(path)) != result["submission_sha256"]:
            raise ValueError("submission already frozen")
    return result


def diagnostic(seed):
    packet, key = generate(seed)
    result = score(packet, key, baseline(packet, observational=True))
    result.update(seed=seed, nodes=packet["nodes"], groups=GROUPS,
                  horizons=packet["horizons"], baseline="observational", diagnostic=True,
                  assigned_count=sum(row["assigned"] for row in packet["observational"]))
    return result


def replay(path):
    saved = read(path)
    result = diagnostic(saved["seed"])
    if saved != result:
        raise ValueError("diagnostic replay mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("new")
    create.add_argument("folder", type=Path)
    create.add_argument("--practice-seed", type=int)
    predict = commands.add_parser("baseline")
    predict.add_argument("packet", type=Path)
    opts = predict.add_mutually_exclusive_group()
    opts.add_argument("--persistence", action="store_true")
    opts.add_argument("--observational", action="store_true")
    check = commands.add_parser("grade")
    check.add_argument("folder", type=Path)
    check.add_argument("submission", type=Path)
    diag = commands.add_parser("diagnostic")
    diag.add_argument("--seed", type=int, default=321)
    commands.add_parser("replay").add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "new":
        result = new(args.folder, args.practice_seed)
    elif args.action == "baseline":
        result = baseline(read(args.packet), args.persistence, args.observational)
    elif args.action == "grade":
        result = grade(args.folder, read(args.submission))
    elif args.action == "replay":
        result = replay(args.report)
    else:
        result = diagnostic(args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
