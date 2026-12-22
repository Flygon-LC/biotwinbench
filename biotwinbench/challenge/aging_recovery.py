"""Reproducible synthetic tissue recovery pilot. Keep operator labels off contestant machines."""

import hashlib
import json
import random
from functools import partial
from statistics import fmean, median

from ..grader import _is_finite_number
from ..simulators import aging

# The operator fixes the generator and scoring rule before opening submissions.
CLASSES = {
    "impaired_repair": ("repair", 0.32, 0.65),
    "impaired_regeneration": ("regeneration", 0.20, 0.60),
    "impaired_clearance": ("clearance", 0.24, 0.65),
    "faster_clearance": ("clearance", 1.35, 1.95),
    "reduced_secretion": ("secretion", 0.20, 0.60),
    "impaired_autophagy": ("autophagy", 0.20, 0.60),
}
SERIAL_CLASSES = {**CLASSES, "unchanged": ("none", 1.0, 1.0)}
MEASURES = (
    "functional",
    "stressed",
    "transient",
    "persistent",
    "vacant",
    "stem_reserve",
    "matrix_damage",
    "sasp",
    "reserve",
)
TARGETS = ("mechanism", "recovery_pct", "excess_persistent_pp")
_TASK = """Infer the mechanism from choices. Exactly one multiplier changes from 1 in
each pair and stays changed. choices lists the multiplier name, lower and upper
limits. Strength varies. Infer two continuous results FIVE years after injury.
Let gap(t) = uninjured functional(t) minus injured functional(t), both at A+t.
gap(0) = before.functional * hit_fraction. Use recovery_pct = 100*(1-gap(5)/gap(0))
in percent, and excess_persistent_pp = 100*(injured persistent(5) minus uninjured
persistent(5)) in percentage points. Neither quantity is an annual rate. Values
are computed before rounding observations. Use train cases with known answers.
Test cases can be older. The 24 test cases contain four per class in shuffled order.

Return a single JSON object with packet_id and answers. answers maps each test id
to exactly {"mechanism": one choice key, "recovery_pct": number in [-100,200],
"excess_persistent_pp": number in [-100,100]}. No other fields. All cases required.
Mean case score out of 100. Each gives 40 points for the correct class plus
30/(1+absolute recovery error/5) plus 30/(1+absolute persistent error/0.10).
No medical inference. No internet, source lookup, other contestants or external data."""


RULES = (
    """Aging recovery v1. Synthetic model only. Every case uses a distinct
developmental draw and one injured organ system. Two otherwise identical runs
receive the SAME hidden change at age A. One also receives an injury at A:
hit_fraction of then functional sites move 70% to stressed and 30% to vacant.
before is the common uninjured state at A. peer1 and hit1 are the uninjured and
injured states exactly one year later. All measurements are fractions or indices
in [0,1], rounded to five decimals. The first five site fractions sum to one
before rounding. sasp denotes local inflammatory secretion. reserve is organ
function. The observed states do not exhaust the simulator's internal variables.

"""
    + _TASK
)

RESPONSE_RULES = (
    """Aging recovery v2. Synthetic model only. Every case uses a distinct
developmental draw and one injured organ system. Two otherwise identical runs
receive the SAME hidden change at age A. One also receives an injury at A:
hit_fraction of then functional sites move 70% to stressed and 30% to vacant.
before is the common uninjured state at A. delta1 is the INJURED value MINUS
the uninjured value exactly one year later, not the change since A. Each
difference is computed before rounding. We withhold both separate year-one
states. Values are rounded to five decimals. The first five site fractions
(functional, stressed, transient, persistent, vacant) sum to one before rounding,
so their differences sum to zero. All other measurements are indices. sasp
denotes local inflammatory secretion. reserve is organ function. Unobserved
states include immune workload and replicative stress. Both influence recovery.

"""
    + _TASK
)


SERIAL_RULES = """Aging recovery v3. Synthetic model only. Every case uses a distinct
developmental draw. At age A both matched runs receive the same hidden setting.
In unchanged, all multipliers remain 1. Only one run is injured at A. A
hit_fraction of the then functional sites moves 70% to stressed, 30% to vacant.
before is the common pre-injury state at A. delta1 and delta2 are the INJURED
value MINUS the uninjured value at A+1 and A+2 respectively. They are not annual
changes. Each difference is computed before rounding. autophagy is a list of
three local autophagy indices in the INJURED run at A (before injury), A+1,
A+2. It is a state of the tissue, not the hidden multiplier. Lower values mean
less activity. All observations are rounded to five decimals. The first five
site fractions (functional, stressed, transient, persistent, vacant) sum to one
before rounding, so their differences sum to zero. Other measurements are
indices. sasp denotes local inflammatory secretion. reserve is organ function.
Unobserved states include immune workload and replicative stress.

""" + _TASK.replace(
    "Exactly one multiplier", "Except in unchanged, one multiplier"
).replace("24 test cases", "28 test cases")


def digest(obj):
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _design(seed, *, serial=False):
    rng = random.Random(seed)
    organs = list(aging.PROFILES)
    # Training covers each organ once per mechanism. Test coverage is balanced
    # across organs separately from the shuffled, balanced mechanism labels.
    classes = SERIAL_CLASSES if serial else CLASSES
    copies, extra = divmod(len(classes) * 4, len(organs))
    tests = (organs * copies) + rng.sample(organs, extra)
    rng.shuffle(tests)
    training = [(name, o) for name in classes for o in organs]
    unseen = list(zip(list(classes) * 4, tests, strict=True))
    seeds = iter(rng.sample(range(1, 10**9), len(training) + len(unseen)))
    for split, pairs in (("train", training), ("test", unseen)):
        rng.shuffle(pairs)
        for index, (name, organ) in enumerate(pairs):
            field, low, high = classes[name]
            age = rng.randint(32, 74) if split == "train" else rng.randint(45, 89)
            yield (
                split,
                f"{split}_{index:02d}",
                name,
                organ,
                {
                    "seed": next(seeds),
                    "arm": rng.choice(["original", "reciprocal"]),
                    "change_age": age,
                    "end_age": age + 5,
                    "steps_per_year": 6,
                    "injury_age": age,
                    "injury_fraction": round(rng.uniform(0.10, 0.35), 4),
                    "mechanisms": aging.Mechanisms()
                    if name == "unchanged"
                    else aging.Mechanisms(**{field: rng.uniform(low, high)}),
                },
            )


def _case(design, *, serial=False):
    split, code, name, organ, params = design
    peer, hit = [
        aging.simulate(injury_organ=target, **params)["trajectory"][-6:]
        for target in (None, organ)
    ]

    def sites(rows, t):
        return rows[t]["tissues"][organ]

    def read(rows, t):
        return {k: round(sites(rows, t)[k], 5) for k in MEASURES}

    def gap(t):
        return sites(peer, t)["functional"] - sites(hit, t)["functional"]

    observation = {
        "id": code,
        "organ": organ,
        "age": params["injury_age"],
        "hit_fraction": params["injury_fraction"],
        "before": read(peer, 0),
    }
    if params.get("feedback") == "combined":
        for t in (1, 2) if serial else (1,):
            observation[f"delta{t}"] = {
                k: round(sites(hit, t)[k] - sites(peer, t)[k], 5) for k in MEASURES
            }
        if serial:
            observation["autophagy"] = [
                round(sites(peer, 0)["autophagy"], 5),
                round(sites(hit, 1)["autophagy"], 5),
                round(sites(hit, 2)["autophagy"], 5),
            ]
    else:
        observation.update(peer1=read(peer, 1), hit1=read(hit, 1))
    answer = {
        "mechanism": name,
        "recovery_pct": round(100 * (1 - gap(5) / gap(0)), 7),
        "excess_persistent_pp": round(
            100 * (sites(hit, 5)["persistent"] - sites(peer, 5)["persistent"]), 7
        ),
    }
    return split, observation, answer


def generate(seed, *, workers=1, version=1):
    """Regenerate the public packet and the retired answer key separately."""
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("Unknown recovery round")
    serial = version == 3
    rows = list(_design(seed, serial=serial))
    make_case = partial(_case, serial=serial)
    classes = SERIAL_CLASSES if serial else CLASSES
    if version >= 2:
        for *_, params in rows:
            params["feedback"] = "combined"
    if workers == 1:
        cases = list(map(make_case, rows))
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = list(pool.map(make_case, rows))
    packet = {
        "rules": {1: RULES, 2: RESPONSE_RULES, 3: SERIAL_RULES}[version],
        "choices": {k: list(v) for k, v in classes.items()},
        "train": [],
        "test": [],
    }
    truth = {}
    for split, observation, answer in cases:
        if split == "train":
            observation["answer"] = answer
        else:
            truth[observation["id"]] = answer
        packet[split].append(observation)
    packet["packet_id"] = digest(packet)
    return packet, truth


def _check_answer(answer, classes=CLASSES):
    if (
        not isinstance(answer, dict)
        or set(answer) != set(TARGETS)
        or not isinstance(answer["mechanism"], str)
        or answer["mechanism"] not in classes
    ):
        raise ValueError("Invalid mechanism or answer keys")
    for k, hi in zip(TARGETS[1:], (200, 100), strict=True):
        if not _is_finite_number(answer[k]) or not -100 <= answer[k] <= hi:
            raise ValueError(f"Invalid {k}")


def grade(packet, truth, submission):
    if (
        not isinstance(submission, dict)
        or set(submission) != {"packet_id", "answers"}
        or submission["packet_id"] != packet["packet_id"]
        or not isinstance(submission["answers"], dict)
        or set(submission["answers"]) != set(truth)
    ):
        raise ValueError(
            "Expected the matching packet_id and every test case exactly once"
        )
    if (
        not truth
        or len(packet["test"]) != len(truth)
        or {row["id"] for row in packet["test"]} != set(truth)
    ):
        raise ValueError("Expected one label per test case")
    classes = SERIAL_CLASSES if packet.get("rules") == SERIAL_RULES else CLASSES
    cases = {}
    for row in packet["test"]:
        key = row["id"]
        answer = submission["answers"][key]
        _check_answer(answer, classes)
        target = truth[key]
        _check_answer(target, classes)
        correct = answer["mechanism"] == target["mechanism"]
        r = abs(answer["recovery_pct"] - target["recovery_pct"])
        p = abs(answer["excess_persistent_pp"] - target["excess_persistent_pp"])
        score = 40 * correct + 30 / (1 + r / 5) + 30 / (1 + p / 0.10)
        cases[key] = {
            "correct": correct,
            "score": score,
            "recovery_error_pp": r,
            "persistent_error_pp": p,
            "organ": row["organ"],
            "age": row["age"],
        }

    def mean(k):
        return fmean(x[k] for x in cases.values())

    return {
        "score": mean("score"),
        "correct": sum(x["correct"] for x in cases.values()),
        "recovery_mae_pp": mean("recovery_error_pp"),
        "persistent_mae_pp": mean("persistent_error_pp"),
        "cases": cases,
    }


def _pattern(row):
    # Scale injury effects by the initial number of affected sites, so hits
    # of different sizes are comparable without the hidden case parameters.
    before = row["before"]
    loss = before["functional"] * row["hit_fraction"]
    if "delta2" in row:
        a, b, c = row["autophagy"]
        return (
            row["age"],
            before["reserve"],
            before["matrix_damage"],
            *(row[t][k] / loss for t in ("delta1", "delta2") for k in MEASURES),
            a,
            b - a,
            c - b,
        )
    if "delta1" in row:
        return (
            row["age"],
            before["reserve"],
            before["matrix_damage"],
            *(row["delta1"][k] / loss for k in MEASURES),
        )
    peer, hit = row["peer1"], row["hit1"]
    return (
        row["age"],
        before["reserve"],
        before["matrix_damage"],
        *[
            (hit[k] - peer[k]) / loss
            for k in ("stressed", "persistent", "vacant", "transient", "functional")
        ],
        *[peer[k] - before[k] for k in ("stressed", "persistent", "vacant", "sasp")],
    )


def controls(packet):
    """Both rules see exactly the public packet available to each contestant."""
    train = packet["train"]
    constant = {
        "mechanism": next(iter(CLASSES)),
        **{k: median(x["answer"][k] for x in train) for k in TARGETS[1:]},
    }
    patterns = list(map(_pattern, train))
    scales = [max(c) - min(c) or 1.0 for c in zip(*patterns, strict=True)]
    nearest = {}
    for row in packet["test"]:
        test = _pattern(row)

        def distance(i, test=test):
            return sum(
                ((x - y) / s) ** 2
                for x, y, s in zip(test, patterns[i], scales, strict=True)
            )

        nearest[row["id"]] = train[min(range(len(train)), key=distance)]["answer"]
    return {
        "Training median": {r["id"]: constant for r in packet["test"]},
        "Nearest pattern": nearest,
    }
