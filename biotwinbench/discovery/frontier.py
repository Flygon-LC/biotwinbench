"""Extrapolation under unfamiliar conditions. Separate from the Discovery v1 composite."""

from __future__ import annotations

import gzip
import json
import math
import random
import re
from importlib import import_module
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import fmean, median

from .inference_theory import _ridge
from .panel import _matches
from .rounds import _unique, digest, encode, read, write

PROTOCOL = "frontier-transfer-1"
FAMILIES = ("contrast", "instrument", "memory", "transport")
DOMAINS = ("shift", "reversal")
CONTROLS = ("mean", "ridge", "nearest7", "quadratic")
DRAWS = 5
MARGIN = 0.25
WORLD_IDS = [f"{family}-{n}" for family in FAMILIES for n in range(1, DRAWS + 1)]


def _engine(family):
    if family not in FAMILIES:
        raise ValueError("Unknown system family")
    return import_module(f".frontier_{family}", __package__)


def _packet(rng, mode):
    worlds, targets = {}, {}
    for wid in WORLD_IDS:
        engine = _engine(wid.split("-")[0])
        worlds[wid], targets[wid] = engine.make(rng.getrandbits(128))
    pack = dict(
        protocol=PROTOCOL,
        mode=mode,
        worlds=worlds,
        instructions=(
            "Each world is independent. Train rows are [feature vector, noisy scalar observation]. "
            "Return clean scalar predictions in test row order for each deployment. Test labels are hidden. "
            "Use only this packet and local computation. No lookup, grader or original source access. "
            "Submit {packet_id: <copy>, predictions: {<world id>: {shift: [48 numbers], reversal: [48 numbers]}}}. "
            "A world passes when your RMSE is at least 25% below the best of training mean, standardized "
            "linear ridge, seven-neighbor and screened quadratic ridge in EACH deployment separately. "
            "Report every world. No reward for omitted forecasts."
        ),
    )
    pack["packet_id"] = digest(pack)
    return pack, targets


def _roster(models):
    if (
        not isinstance(models, list)
        or not models
        or any(type(m) is not str or not re.fullmatch("[a-z0-9][a-z0-9-]{0,50}", m) for m in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError("Use distinct lowercase participant names")


def new(root, models, seed=None):
    _roster(models)
    rng = random.SystemRandom() if seed is None else random.Random(seed)
    packet, targets = _packet(rng, "blind" if seed is None else "practice")
    root.mkdir(mode=0o700, parents=True)
    (root / "private").mkdir(mode=0o700)
    (root / "inbox").mkdir()
    write(root / "public.json", packet)
    write(
        root / "private/key.json",
        dict(
            packet_id=packet["packet_id"],
            models=models,
            targets=targets,
            commitment=digest([models, targets]),
        ),
    )
    return dict(packet_id=packet["packet_id"], mode=packet["mode"], models=models, worlds=len(WORLD_IDS))


def _standardize(train):
    columns = list(zip(*train))
    centers = list(map(fmean, columns))
    scales = [math.sqrt(fmean((v - m) ** 2 for v in c)) or 1.0 for m, c in zip(centers, columns)]
    return lambda x: [(v - m) / s for v, m, s in zip(x, centers, scales)]


def controls(world):
    """Fit each comparator once, using the training portion only."""
    x, y = zip(*world["train"])
    center = fmean(y)
    transform = _standardize(x)
    train = [transform(row) for row in x]
    width = len(x[0])

    def ridge(rows):
        size = len(rows[0])
        weights = _ridge(list(zip(rows, y)), size)
        return lambda x: weights["bias"] + math.fsum(t["coef"] * v for t, v in zip(weights["terms"], x))

    linear = ridge(train)

    def nearest(row):
        pairs = sorted((math.dist(row, source), i) for i, source in enumerate(train))
        return fmean(y[i] for _, i in pairs[:7])

    def corr(pair):
        a, b = pair
        col = [row[a] * row[b] for row in train]
        m = fmean(col)
        return abs(math.fsum((v - m) * (label - center) for v, label in zip(col, y))) / max(
            1e-12, math.sqrt(math.fsum((v - m) ** 2 for v in col))
        )

    selected = sorted(combinations_with_replacement(range(width), 2), key=corr, reverse=True)[:15]

    def products(row):
        return [row[i] * row[j] for i, j in selected]

    scale_products = _standardize([products(row) for row in train])
    quadratic = ridge([scale_products(products(row)) for row in train])
    result = {k: {} for k in CONTROLS}
    for domain in DOMAINS:
        test = [transform(row) for row in world["test"][domain]]
        result["mean"][domain] = [center] * len(test)
        result["ridge"][domain] = [linear(row) for row in test]
        result["nearest7"][domain] = [nearest(row) for row in test]
        result["quadratic"][domain] = [quadratic(scale_products(products(row))) for row in test]
    return result


def _validate_packet(public):
    if (
        public.get("protocol") != PROTOCOL
        or public.get("mode") not in ("practice", "blind")
        or public.get("packet_id") != digest({k: v for k, v in public.items() if k != "packet_id"})
        or set(public.get("worlds", {})) != set(WORLD_IDS)
    ):
        raise ValueError("Invalid or changed public packet")


def _valid(values):
    return (
        isinstance(values, dict)
        and values.keys() == set(DOMAINS)
        and all(
            isinstance(v, list)
            and len(v) == 48
            and all(type(x) in (int, float) and abs(x) <= 1e8 for x in v)
            for v in values.values()
        )
    )


def preflight(public, submission):
    _validate_packet(public)
    if (
        not isinstance(submission, dict)
        or set(submission) != {"packet_id", "predictions"}
        or submission["packet_id"] != public["packet_id"]
    ):
        raise ValueError("Incorrect packet ID or envelope")
    answers = submission["predictions"]
    if not isinstance(answers, dict) or answers.keys() - set(WORLD_IDS):
        raise ValueError("Unexpected prediction IDs")
    missing = sorted(set(WORLD_IDS) - answers.keys())
    malformed = sorted(k for k, v in answers.items() if not _valid(v))
    return dict(ready=not missing and not malformed, missing=missing, malformed=malformed)


def _rmse(a, b):
    return math.sqrt(fmean((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def _losses(targets, predictions):
    return {d: {k: _rmse(targets[d], v[d]) for k, v in predictions.items()} for d in DOMAINS}


def _world_score(truth, losses, answer):
    if not _valid(answer):
        return dict(status="invalid", passed=False, worst_skill=None)
    splits = {}
    for d in DOMAINS:
        best = min(losses[d].values())
        if best <= 1e-12:
            raise ValueError("Saturated comparator, review the design")
        error = _rmse(truth[d], answer[d])
        splits[d] = dict(rmse=error, skill=1 - error / best)
    worst = min(v["skill"] for v in splits.values())
    return dict(status="ok", passed=worst >= MARGIN, worst_skill=worst, deployments=splits)


def _summary(scores):
    def summarize(group):
        vals = [r["worst_skill"] for r in group if r["status"] == "ok"]
        return dict(
            issued=len(group),
            valid=len(vals),
            passed=sum(r["passed"] for r in group),
            median_worst_skill=median(vals) if len(vals) == len(group) else None,
        )

    return dict(
        **summarize(list(scores.values())),
        families={
            family: summarize([r for wid, r in scores.items() if wid.startswith(family + "-")])
            for family in FAMILIES
        },
        worlds=scores,
    )


def _validate(public, key, submissions):
    _validate_packet(public)
    _roster(key["models"])
    if (
        key["packet_id"] != public["packet_id"]
        or digest([key["models"], key["targets"]]) != key["commitment"]
        or key["targets"].keys() != set(WORLD_IDS)
        or not all(map(_valid, key["targets"].values()))
    ):
        raise ValueError("Invalid or changed private key")
    if set(key["models"]) != submissions.keys():
        raise ValueError("All registered entrants must submit before any feedback")
    for submission in submissions.values():
        preflight(public, submission)


def _evaluate(public, key, submissions):
    errors = {}
    records = {m: {} for m in submissions}
    for wid, world in public["worlds"].items():
        truth = key["targets"][wid]
        errors[wid] = _losses(truth, controls(world))
        for model, entry in submissions.items():
            records[model][wid] = _world_score(truth, errors[wid], entry["predictions"].get(wid))
    return dict(
        protocol=PROTOCOL,
        mode=public["mode"],
        packet_id=public["packet_id"],
        margin=MARGIN,
        submissions={m: digest(entry) for m, entry in submissions.items()},
        models={m: _summary(rows) for m, rows in records.items()},
        control_rmse=errors,
    )


def _freeze(root):
    public = read(root / "public.json")
    key = read(root / "private/key.json")
    _roster(key["models"])
    paths = {m: root / "inbox" / f"{m}.json" for m in key["models"]}
    submissions = {m: read(path, limit=1 << 20) for m, path in paths.items() if path.is_file()}
    _validate(public, key, submissions)
    if public["mode"] == "blind":
        seal = root / "private/committed.json"
        commit = dict(packet_id=public["packet_id"], key=key["commitment"], entries=digest(submissions))
        try:
            write(seal, commit)
        except FileExistsError:
            if read(seal) != commit:
                raise ValueError("Blind panel already frozen") from None
    return public, key, submissions


def grade(root):
    return _evaluate(*_freeze(root))


def retire(root, dest):
    """Declassify only synthetic fixtures and predictions from a closed pilot."""
    public, key, entries = _freeze(root)
    result = _evaluate(public, key, entries)
    payload = encode(dict(public=public, key=key, submissions=entries))
    if len(payload) > 64 << 20:
        raise ValueError("Oversized archive")
    dest.mkdir(mode=0o700, parents=True)
    with (dest / "retired.json.gz").open("xb") as out:
        out.write(gzip.compress(payload, mtime=0))
    write(dest / "results.json", result)
    return result


def replay(dest):
    with gzip.open(dest / "retired.json.gz", "rb") as stream:
        raw = stream.read((64 << 20) + 1)
    if len(raw) > 64 << 20:
        raise ValueError("Oversized archive")
    data = json.loads(raw, object_pairs_hook=_unique)
    encode(data)
    _validate(**data)
    result = _evaluate(**data)
    if not _matches(result, read(dest / "results.json")):
        raise ValueError("Changed frontier results")
    return result


def check(draws=12):
    if not 1 <= draws <= 1000:
        raise ValueError("Expected 1 to 1000 draws")
    families = {}
    for family in FAMILIES:
        module = _engine(family)
        rows = []
        for seed in range(draws):
            public, truth = module.make(seed)
            policies = controls(public)
            errors = _losses(truth, policies)
            skills = {
                m: _world_score(truth, errors, answer)["worst_skill"] for m, answer in policies.items()
            }
            ref = _world_score(truth, errors, module.reference(public))
            rows.append(
                dict(seed=seed, reference=ref["worst_skill"], passed=ref["passed"], controls=skills)
            )
        families[family] = dict(
            reference_passes=sum(row["passed"] for row in rows),
            control_passes={m: sum(row["controls"][m] >= MARGIN for row in rows) for m in CONTROLS},
            draws=rows,
        )
    return dict(protocol=PROTOCOL, draws=draws, families=families)


def configure(commands):
    parser = commands.add_parser("frontier", help="Test hidden mechanisms under two changes per world")
    operations = parser.add_subparsers(dest="operation", required=True)
    for name in ("new", "preflight", "grade", "retire", "replay", "check"):
        op = operations.add_parser(name)
        if name == "check":
            op.add_argument("--draws", type=int, default=16)
        elif name == "preflight":
            op.add_argument("public", type=Path)
            op.add_argument("submission", type=Path)
        else:
            op.add_argument("folder", type=Path)
            if name == "new":
                op.add_argument("--models", nargs="+", required=True)
                op.add_argument("--practice-seed", type=int)
            elif name == "retire":
                op.add_argument("destination", type=Path)


def run(args):
    if args.operation == "new":
        result = new(args.folder, args.models, args.practice_seed)
    elif args.operation == "preflight":
        result = preflight(read(args.public), read(args.submission, limit=1 << 20))
    elif args.operation == "grade":
        result = grade(args.folder)
    elif args.operation == "retire":
        result = retire(args.folder, args.destination)
    elif args.operation == "replay":
        result = replay(args.folder)
    else:
        result = check(args.draws)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.operation == "preflight" and not result["ready"])
