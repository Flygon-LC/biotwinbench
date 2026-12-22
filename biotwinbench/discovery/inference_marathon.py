"""A delayed information allocation game on fictional discrete regimes."""

from __future__ import annotations

import math
from statistics import fmean


def _epoch_design(rng, delays):
    # Exact tests form a shuffled, conditional decision tree. Which test
    # separates the remaining states depends on every earlier result.
    n = 2 ** len(delays)
    codes = rng.sample(range(n), n)
    sensors = []
    for depth, delay in enumerate(delays):
        width = n // (2**depth)
        for start in range(0, n, width):
            subset = [int(start + width // 2 <= c < start + width) for c in codes]
            sensors.append({"mapping": subset, "cost": 2, "delay": delay, "dropout": 0, "flip": 0})
    for j in range(len(delays) + 3):
        mapping = [rng.randrange(2) for _ in range(n)]
        sensors.append(
            {
                "mapping": mapping,
                "cost": 1,
                "delay": rng.randint(1, 5),
                "dropout": rng.choice([0.05, 0.15]),
                "flip": rng.choice([0, 0.08]),
            }
        )
    rng.shuffle(sensors)
    return sensors


def make(index, rng):
    level, family = divmod(index, 10)
    horizon = (50, 100, 200)[level]
    count = (4, 6, 9)[level] + family % 2
    bits = 3 + level
    delays = [1 + ((family >> d) & 1) for d in range(bits)]
    delays[0] += family // 8
    grace = sum(delays)
    n = 2**bits
    blocks, states = [], []
    for epoch in range(count):
        start, end = horizon * epoch // count, horizon * (epoch + 1) // count
        rng.shuffle(delays)
        sensors = _epoch_design(rng, delays)
        blocks.append({"start": start, "end": end, "first_scored": start + grace, "sensors": sensors})
        states.append(rng.randrange(n))
    profiles = [[round(rng.uniform(-1, 1), 6) for _ in range(n)] for _ in range(horizon)]
    nominal = 2 * bits * count
    public = {
        "kind": "marathon",
        "horizon": horizon,
        "budget": nominal + count,
        "efficient_spend": nominal,
        "epochs": blocks,
        "profiles": profiles,
        "prompt": (
            "Forecast a fictional changing system, one JSON action per tick. Zero-based ticks "
            "and indices. Each [start,end) epoch independently chooses one hidden state among "
            "the profile columns. At tick t, forecast profiles[t][state], state the best column "
            "and log a notebook note (1-160 characters). Buy at most one current sensor using "
            "its index, or null to wait. Sensor mapping[state] is a bit, independently lost "
            "with dropout probability (null reading), otherwise reversed with flip probability. "
            "A purchase at t with delay d returns after action t+d-1, usable at t+d. Replies "
            "identify the original tick. Late replies can cross epochs. Budget is shared. "
            "Predictions and state accuracy count from first_scored through end-1 in each epoch. "
            "Planning measures how well the sensors delivered by first_scored distinguish "
            "the state. Full efficiency credit applies through efficient_spend. "
            "The notebook is your accumulated transcript and is returned on the final tick."
        ),
        "schema": {
            "sensor": "index or null",
            "state": "column index",
            "prediction": "number [-1,1]",
            "note": "nonblank string, max 160 characters",
        },
    }
    private = {"states": states, "noise": [rng.random() for _ in range(horizon)]}
    private["baseline"] = {
        "actions": [
            {
                "sensor": None,
                "state": 0,
                "prediction": fmean(row),
                "note": "No sensors, average over columns",
            }
            for row in profiles
        ]
    }
    # Derive the reference via the same one-action-at-a-time interface the
    # participant receives. No hidden labels are consulted by the policy.
    history = []
    spent = 0

    def send(action):
        nonlocal spent
        cost, reply = step(public, private, history, spent, action)
        spent += cost
        history.append(action)
        return reply

    policy(public, send)
    private["reference"] = {"actions": history}
    return public, private


def policy(public, send):
    """Ask a balanced, reliable question conditional on all earlier answers."""
    for block in public["epochs"]:
        start = block["start"]
        sensors = block["sensors"]
        candidates = list(range(len(public["profiles"][start])))
        waiting = False
        for tick in range(start, block["end"]):
            index = None
            if len(candidates) > 1 and not waiting:
                index = next(
                    i
                    for i, sensor in enumerate(sensors)
                    if sensor["dropout"] == 0
                    and sensor["flip"] == 0
                    and 2 * sum(sensor["mapping"][x] for x in candidates) == len(candidates)
                )
                waiting = True
            reply = send(
                {
                    "sensor": index,
                    "state": candidates[0],
                    "prediction": fmean(public["profiles"][tick][x] for x in candidates),
                    "note": "Remaining states " + ",".join(map(str, candidates)),
                }
            )
            for obs in reply["observations"]:
                if obs["source"] >= start:
                    waiting = False
                    mapping = sensors[obs["sensor"]]["mapping"]
                    candidates = [x for x in candidates if mapping[x] == obs["reading"]]
    return reply


def _epoch(public, tick):
    for j, block in enumerate(public["epochs"]):
        if block["start"] <= tick < block["end"]:
            return j, block
    raise ValueError("Horizon exceeded")


def _reading(private, j, tick, sensor):
    y = sensor["mapping"][private["states"][j]]
    u = private["noise"][tick]
    if u < sensor["dropout"]:
        return None
    return y ^ int(u < sensor["dropout"] + (1 - sensor["dropout"]) * sensor["flip"])


def step(public, private, history, spent, action):
    tick = len(history)
    _, block = _epoch(public, tick)
    if not isinstance(action, dict) or set(action) != set(public["schema"]):
        raise ValueError("Each action requires sensor, state, prediction and note")
    idx, state, forecast, note = (action[k] for k in ("sensor", "state", "prediction", "note"))
    if idx is not None and (type(idx) is not int or not 0 <= idx < len(block["sensors"])):
        raise ValueError("Invalid sensor")
    if type(state) is not int or not 0 <= state < len(public["profiles"][tick]):
        raise ValueError("Invalid state")
    if type(forecast) not in (int, float) or not -1 <= forecast <= 1:
        raise ValueError("Prediction must be finite and in [-1,1]")
    if not isinstance(note, str) or not note.strip() or len(note) > 160:
        raise ValueError("Notebook note missing or too long")
    cost = 0 if idx is None else block["sensors"][idx]["cost"]
    if spent + cost > public["budget"]:
        raise ValueError("Sensor would exceed budget")
    due = []
    # Longest possible delay in the generated worlds is 5 ticks.
    for t in range(max(0, tick - 4), tick + 1):
        selected = idx if t == tick else history[t]["sensor"]
        if selected is None:
            continue
        epoch, source = _epoch(public, t)
        sensor = source["sensors"][selected]
        if t + sensor["delay"] == tick + 1:
            due.append({"source": t, "sensor": selected, "reading": _reading(private, epoch, t, sensor)})
    return cost, {"tick": tick + 1, "remaining": public["budget"] - spent - cost, "observations": due}


def evaluate(public, private, answer):
    actions = answer.get("actions")
    if not isinstance(actions, list) or len(actions) != public["horizon"]:
        raise ValueError("Expected a complete action transcript")
    history = []
    planning = []
    possible = set()
    absolute_loss = reference_loss = 0.0
    correct = scored = spent = 0
    profiles = public["profiles"]
    n = len(profiles[0])
    for tick, action in enumerate(actions):
        j, block = _epoch(public, tick)
        actual = private["states"][j]
        if tick == block["start"]:
            possible = set(range(n))
        if tick == block["first_scored"]:
            # Ideal distinguishability with delivered, non-dropped channels;
            # compare sensor maps, rather than penalizing a noisy flip twice.
            planning.append(1 - math.log(len(possible), n))
        if tick >= block["first_scored"]:
            y = profiles[tick][actual]
            scored += 1
        cost, reply = step(public, private, history, spent, action)
        spent += cost
        history.append(action)
        if tick >= block["first_scored"]:
            correct += int(action["state"] == actual)
            absolute_loss += abs(action["prediction"] - y)
            reference_loss += abs(fmean(profiles[tick]) - y)
        for obs in reply["observations"]:
            if obs["source"] < block["start"] or obs["reading"] is None:
                continue
            mapping = block["sensors"][obs["sensor"]]["mapping"]
            possible = {k for k in possible if mapping[k] == mapping[actual]}
    skill = max(0.0, 1 - absolute_loss / max(reference_loss, 1e-12))
    state_accuracy = correct / scored
    reserve = public["budget"] - public["efficient_spend"]
    efficiency = min(1.0, (public["budget"] - spent) / reserve)
    return {
        "prediction": skill,
        "discovery": state_accuracy,
        "planning": fmean(planning),
        "efficiency": efficiency * min(skill, state_accuracy),
    }
