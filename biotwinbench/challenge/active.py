"""Operator-run adaptive identification, over one JSON-lines pipe per session.

All clocks, quantities and observations belong to dimensionless toy models.
Calibration and the final query each start from the same initial state.
"""

from copy import deepcopy
import json
from random import Random

BUDGET = 3
TRACKS = {
    "pol_x8": "Synthetic proofreading handoff time",
    "telo_x8": "Synthetic shortest-end trimming threshold",
    "ont_x": "Synthetic relay activation threshold",
}


def _proofreading(p, drive, initial):
    old, new, queue, escaped = initial, 0, 0, 0
    streak = 0
    for t, demand in enumerate(drive, 1):
        old = max(0, old - p["decay"])
        if t >= p["onset"]:
            new = min(p["limit"], new + p["synthesis"])
        escaped += max(0, queue - new)
        free = max(0, new - queue)
        queue = max(0, demand - old - free)
        streak = streak + 1 if new > old and not queue else 0
        yield {"queue": queue, "escaped": escaped, "reserve": old + free}, streak >= 2


def _telomere(p, drive, initial):
    ends = initial
    trimmed = streak = 0
    for t, amount in enumerate(drive, 1):
        ends = [max(0, v - p["loss"] - (p["skew"] if (i+t) % 3 == 0 else 0))
                for i, v in enumerate(ends)]
        for i in sorted(range(len(ends)), key=ends.__getitem__)[:p["slots"]]:
            ends[i] += amount
        for i, v in enumerate(ends):
            excess = max(0, v - p["cap"])
            removed = (excess + 1) // 2
            trimmed += removed
            ends[i] -= removed
        shortest = min(ends)
        streak = streak + 1 if shortest <= 20 else 0
        yield {"shortest": shortest, "total": sum(ends), "trimmed": trimmed}, streak >= 2


def _relay(p, drive, initial):
    charge = [0] * initial
    wait = [0] * initial
    fired = [0] * initial
    count = 0
    for stimulus in drive:
        previous = [0, *fired, 0]
        for i in range(initial):
            charge[i] = max(0, charge[i] - p["leak"]) + p["gain"] * (previous[i] + previous[i+2])
            if i == 0:
                charge[i] += stimulus
            fired[i] = int(wait[i] == 0 and charge[i] >= p["threshold"])
            if fired[i]:
                charge[i] -= p["threshold"]
                wait[i] = p["pause"]
                count += 1
            else:
                wait[i] = max(0, wait[i]-1)
        yield {"charge": sum(charge), "fired": count, "cooldown": sum(wait)}, bool(fired[-1])


_DYNAMICS = {"pol_x8": _proofreading, "telo_x8": _telomere, "ont_x": _relay}
_RULES = {
    "pol_x8": (
        "Start old service at initial. New service, queue and cumulative escaped start at zero. "
        "Each tick reduce old by decay to a floor of zero. From onset inclusive, grow new by "
        "synthesis up to limit. Apply new to the previous queue first. Add any unserved queue "
        "to escaped and discard it. Reserve is old plus unused new. The new queue is current "
        "drive in excess of reserve, floored at zero. Neither service level is consumed across "
        "ticks. Report the second tick of the first consecutive pair with new greater than old "
        "and an empty new queue on both ticks."
    ),
    "telo_x8": (
        "Start from the 92 lengths in initial. Subtract loss from each end plus an extra skew "
        "where the zero-based end index plus tick is divisible by three. Floor at zero. "
        "Rank from shortest to longest, lower index first for ties. Select the first 'slots' "
        "ends and add this tick's drive to each. Remove half of each end's positive excess over cap "
        "rounded up, accumulating all removals as trimmed from zero. Observe shortest length "
        "and total length after trimming. Report the second tick of the first consecutive pair "
        "whose shortest lengths are both at most 20."
    ),
    "ont_x": (
        "Use a line of initial sites with zero charge, cooldown and prior firing. Update "
        "simultaneously. Reduce each charge by leak to a floor of zero. Add gain for each "
        "immediate neighbor fired on the previous tick (no wrap) and add current drive to "
        "the leftmost site only. A site with zero cooldown and charge at least threshold "
        "fires once, spends threshold and sets cooldown to pause. All other sites keep the new "
        "charge and reduce cooldown by one to a floor of zero. Observe sums across sites of "
        "charge and cooldown, plus fired as the cumulative number of firings across all sites. "
        "Report the first tick the rightmost site fires."
    ),
}
_RANGES = {
    "pol_x8": {"decay": (1, 4), "onset": (2, 8), "synthesis": (1, 6), "limit": (12, 24)},
    "telo_x8": {"loss": (1, 4), "skew": (1, 5), "slots": (10, 35), "cap": (38, 54)},
    "ont_x": {"gain": (5, 11), "threshold": (7, 12), "leak": (0, 2), "pause": (1, 3)},
}


def _first(trace):
    return next((t for t, (_, event) in enumerate(trace, 1) if event), -1)


def _design(rng, traces):
    # Every possible threshold sensor is equivalent to a cutoff at an
    # observed value. Group them by the partitions they induce on candidates.
    pool = {}
    for tick, rows in enumerate(zip(*traces, strict=True), 1):
        for channel in rows[0]:
            vals = [r[channel] for r in rows]
            for level in sorted(set(vals))[1:]:
                bits = tuple(int(v >= level) for v in vals)
                pool.setdefault(bits, []).append({"tick": tick, "channel": channel, "cutoff": level})
    masks = list(pool)
    rng.shuffle(masks)

    def tree(group):
        if len(group) == 1:
            return []
        for mask in masks:
            # After the root split, require a locally balanced test that
            # would not split the whole panel evenly.
            if len(group) < 8 and sum(mask) == 4:
                continue
            yes = [i for i in group if mask[i]]
            if len(yes)*2 != len(group):
                continue
            left = tree(yes)
            right = tree([i for i in group if not mask[i]])
            if left is not None and right is not None:
                return [mask, *left, *right]
        return None

    path = tree(range(8))
    if path is None:
        return None
    chosen = list(dict.fromkeys(path))
    # Eight different static 3-bit words require three globally balanced
    # columns. Include at most two, even after adding distractors.
    for mask in masks:
        if mask in chosen or tuple(1-b for b in mask) in chosen:
            continue
        if sum(mask) == 4 and sum(sum(m) == 4 for m in chosen) >= 2:
            continue
        chosen.append(mask)
        if len(chosen) == 12:
            break
    rng.shuffle(chosen)
    return {str(i): rng.choice(pool[mask]) for i, mask in enumerate(chosen)}


def _reading(trace, sensor):
    return int(trace[sensor["tick"] - 1][sensor["channel"]] >= sensor["cutoff"])


class Experiment:
    """Three noisy binary observations can identify all eight candidates adaptively."""

    def __init__(self, family, seed):
        self.family = family
        run = _DYNAMICS[family]
        rng = Random(f"panel-2:{family}:{seed}")
        if family == "pol_x8":
            self.initial, bounds = 16, (7, 21)
        elif family == "telo_x8":
            self.initial, bounds = [rng.randint(35, 56) for _ in range(92)], (3, 10)
        else:
            self.initial, bounds = 6, (5, 12)
        self.calibration = [rng.randint(*bounds) for _ in range(15)]
        self.query = [rng.randint(*bounds) for _ in range(30)]
        for _ in range(64):
            self.choices = {str(i): {k: rng.randint(*v) for k, v in _RANGES[family].items()}
                            for i in range(8)}
            ticks = [_first(run(p, self.query, self.initial)) for p in self.choices.values()]
            if len(set(ticks)) < 4:
                continue
            traces = [[r for r, _ in run(p, self.calibration, self.initial)] for p in self.choices.values()]
            self.sensors = _design(rng, traces)
            if self.sensors:
                break
        else:
            raise ValueError("Failed to draw an adaptive calibration panel")
        self.actual = Random(f"model-2:{family}:{seed}").randrange(8)
        noise = Random(f"noise-2:{family}:{seed}")
        self.noise = {s: noise.uniform(-0.18, 0.18) for s in self.sensors}
        self.used = set()
        self.closed = False

    def packet(self):
        return deepcopy({
            "task": TRACKS[self.family], "budget": BUDGET, "candidates": self.choices,
            "sensors": self.sensors, "initial": self.initial,
            "calibration": self.calibration, "query": self.query,
            "instructions": (
                'Send {"query":"sensor ID"} up to three times, then {"model":index,"tick":integer}. '
                "Use integer model indices 0..7. Both dimensionless runs start afresh. The two "
                "arrays are drives, one entry per tick from tick 1. Each sensor reports 1 if its "
                "channel after the given calibration tick is at least cutoff, else 0, plus "
                "additive error bounded by 0.18 in either case. Determine the hidden candidate "
                "and report the event tick on the query drive, or -1 if absent through its end. "
                + _RULES[self.family]
            ),
        })

    def step(self, message):
        if self.closed:
            raise ValueError("Session closed")
        if isinstance(message, dict) and set(message) == {"query"}:
            key = message["query"]
            if not isinstance(key, str) or key not in self.sensors or key in self.used:
                raise ValueError("Invalid or repeated sensor")
            if len(self.used) >= BUDGET:
                raise ValueError("Query budget exhausted")
            self.used.add(key)
            run = _DYNAMICS[self.family]
            trace = [r for r, _ in run(self.choices[str(self.actual)], self.calibration, self.initial)]
            return {"reading": _reading(trace, self.sensors[key]) + self.noise[key],
                    "remaining": BUDGET-len(self.used)}
        if not isinstance(message, dict) or set(message) != {"model", "tick"} or any(
                type(v) is not int for v in message.values()):
            raise ValueError("Expected a sensor ID or an integer model and tick")
        self.closed = True
        tick = _first(_DYNAMICS[self.family](self.choices[str(self.actual)], self.query, self.initial))
        return {"passed": message == {"model": self.actual, "tick": tick}, "queries": len(self.used)}


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def serve(family, seed, source, sink):
    """The operator owns this process. Expose stdin/stdout only, never seed or filesystem."""
    session = Experiment(family, seed)
    print(json.dumps(session.packet()), file=sink, flush=True)
    for line in source:
        try:
            response = session.step(json.loads(line, object_pairs_hook=_object))
        except (json.JSONDecodeError, RecursionError):
            response = {"error": "Invalid JSON"}
        except ValueError as exc:
            response = {"error": str(exc)}
        print(json.dumps(response), file=sink, flush=True)
        if session.closed:
            return 0 if response["passed"] else 1
    return 1
