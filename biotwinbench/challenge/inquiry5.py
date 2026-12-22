"""Inference of an unknown finite state machine under missing observations."""

import hashlib
from random import Random

from .inquiry5_format import FIELDS, HORIZON, SYMBOLS, TESTS, TestFormatError, validate
from .inquiry5_format import word as valid_word
from .rounds import encode

TRACK = "inquiry-5"
BUDGET = 120


def _rng(seed, purpose):
    digest = hashlib.sha256(encode([TRACK, seed, purpose])).digest()
    return Random(int.from_bytes(digest, "big"))


def _reachable(rows, start, depth=None):
    seen = {start}
    todo = [(start, 0)]
    for state, steps in todo:
        if steps == depth:
            break
        for target in rows[state]:
            if target not in seen:
                seen.add(target)
                todo.append((target, steps + 1))
    return len(seen)


def _law(rng):
    n = rng.randint(9, 12)
    while True:
        rows = [[rng.randrange(n) for _ in SYMBOLS] for _ in range(n)]
        if _reachable(rows, 0, 8) != n:
            continue
        if any(_reachable(rows, start) != n for start in range(n)):
            continue
        bits = [rng.randrange(2) for _ in rows]
        first = [(bits[i], *(bits[j] for j in row)) for i, row in enumerate(rows)]
        if len(set(first)) == n:
            continue  # At least one pair must look identical one step ahead.
        second = {(bits[i], *(first[j] for j in row)) for i, row in enumerate(rows)}
        if len(second) == n:
            return {"bits": bits, "next": rows}


def _trace(model, word):
    state = 0
    output = []
    for symbol in word:
        state = model["next"][state][symbol]
        output.append(model["bits"][state])
    return output


class Inquiry5:
    track = TRACK
    budget = BUDGET

    def __init__(self, seed):
        if not isinstance(seed, str) or not seed.strip():
            raise ValueError("A nonempty seed is required")
        self._model = _law(_rng(seed, "law"))
        self._trial = f"{_rng(seed, 'trial').getrandbits(128):032x}"
        self._sensor = _rng(seed, "sensor")
        self.runs = []
        self.closed = False

    def packet(self, *, pilot=False):
        data = {
            "track": TRACK,
            "instructions": PILOT_RULES if pilot else RULES,
            "states": len(self._model["bits"]),
            "initial": self._model["bits"][0],
            "budget": self.budget,
            "tests": TESTS,
            "horizon": HORIZON,
            "trial": self._trial,
        }
        return {**data, "packet_id": hashlib.sha256(encode(data)).hexdigest()}

    def step(self, action):
        if self.closed:
            raise ValueError("Episode closed")
        fields = set(action) if isinstance(action, dict) else set()
        if fields == {"run"}:
            word = action["run"]
            if len(self.runs) >= self.budget:
                raise ValueError("Experiment budget exhausted")
            if not valid_word(word, 2, 12):
                raise ValueError("Expected 2 to 12 symbols in {0,1,2}")
            y = _trace(self._model, word)
            y[self._sensor.randrange(len(word))] = None
            self.runs.append((word[:], y[:]))
            return {
                "id": len(self.runs) - 1,
                "y": y,
                "remaining": self.budget - len(self.runs),
            }
        if fields != FIELDS:
            raise ValueError("Expected exactly a run or a final submission")
        self.closed = True
        return _grade(self._model, self.runs, action)


def _equivalent(left, right):
    # Explore the reachable product. This covers words of arbitrary length,
    # including the empty word, without assuming matching state labels.
    seen = {(0, 0)}
    queue = [(0, 0)]
    for i, j in queue:
        if left["bits"][i] != right["bits"][j]:
            return False
        for pair in zip(left["next"][i], right["next"][j], strict=True):
            if pair not in seen:
                seen.add(pair)
                queue.append(pair)
    return True


def _covered(model, runs):
    visited = set()
    for word, _ in runs:
        state = 0
        for a in word:
            visited.add((state, a))
            state = model["next"][state][a]
    return len(visited)


def _undetected(model, tests, expected):
    rows = model["next"]
    misses = 0
    for i, row in enumerate(rows):
        for a, target in enumerate(row):
            for alt in range(len(rows)):
                if alt == target:
                    continue
                mutant = {"bits": model["bits"], "next": rows[:]}
                mutant["next"][i] = row[:]
                mutant["next"][i][a] = alt
                if all(
                    _trace(mutant, word) == y
                    for word, y in zip(tests, expected, strict=True)
                ):
                    misses += 1
    return misses


def _grade(truth, runs, action):
    n = len(truth["bits"])
    model, tests, forecast = (action[key] for key in ("model", "tests", "forecast"))
    try:
        validate(action, n)
    except ValueError as exc:
        # Preserve the exact error categories in retired operator transcripts.
        error = (
            "Invalid tests or forecasts"
            if isinstance(exc, TestFormatError)
            else "Invalid state machine"
        )
        return {"passed": False, "runs": len(runs), "error": error}
    expected = [_trace(truth, w) for w in tests]
    missed = _undetected(truth, tests, expected)
    visited = _covered(truth, runs)
    checks = {
        "mechanism": _equivalent(truth, model),
        "evidence": visited == n * 3,
        "design": len(set(map(tuple, tests))) == TESTS,
        "forecast": forecast == expected,
        "falsification": missed == 0,
    }
    return {
        "passed": all(checks.values()),
        "runs": len(runs),
        "checks": checks,
        "visited_edges": visited,
        "undetected_alternatives": missed,
    }


PILOT_RULES = """Infer the entire transition rule of a deterministic device. It has
exactly the stated number of hidden states. Each state has a fixed bit (0 or 1)
on its display. Each command (integer 0, 1 or 2) takes the device to one state.
There is no given formula or layout for these transitions. The packet's initial
bit is the display at reset. Any state can reach any other. All states are
reachable from reset within eight
commands. Every pair of states differs in display either immediately or after
some common sequence of one or two commands. Some pairs require two.

Each experiment starts at reset. Send {"run":[0,2,1,...]} with 2 to 12
commands. Receive {"id":i,"y":[...],"remaining":k}. IDs start at zero.
y[t] is the display AFTER command t. Exactly one uniformly chosen reading
in each experiment is lost (null). Other readings are exact. This does not
change transitions. You may repeat experiments. Use at most the packet budget.
Invalid requests return an error without spending a run. Local computation
and mock devices are allowed. Use only this packet and your observations.

Submit one final object directly, with all placeholders filled in:
{"model":{"bits":[...],"next":[[a,b,c],...]},"tests":[...],"forecast":[...]}.
Use state indices 0 through states-1, with 0 for reset. Other labels are
arbitrary. bits[i] is the integer display bit at state i. next[i] is a list
of three integer destinations from state i for commands 0,1,2 respectively.
Your model must reproduce every possible command sequence, including reset.
Your active experiments together must traverse every state-command edge of
the device. A lost reading still counts as traversal.

Design six DISTINCT tests, each exactly 48 commands from reset. For each,
predict the 48 integer display bits after successive commands, with no losses.
Submit the six command lists in tests and the six corresponding bit lists
in forecast. All predictions must be correct. Consider EVERY alternative
device obtained by redirecting just one transition to any different state,
keeping all other transitions and bits fixed. Each alternative must change
at least one predicted bit somewhere in these six tests. This includes
alternatives that are no longer strongly connected. A recognized final object
ends the episode even if malformed. All tasks concern synthetic devices."""

# The pilot and live task use identical scoring, budgets and device streams.
RULES = PILOT_RULES.replace("within eight\ncommands.", "within eight commands.") + """

Use this packet's states count, which may change between episodes. Only an
object with exactly the three top-level keys model, tests, forecast is a final
submission. You may check its format offline with inquiry5_format.py if supplied.
Malformed final arrays fail without per-check grades. Otherwise all five checks
must pass. There is no bonus for unused runs.
- mechanism checks equivalence on every history, starting at model.bits[0].
- evidence counts traversals in accepted run actions only.
- design requires distinct command lists. Forecasts may coincide.
- forecast checks all bits after commands. Omit the reset bit.
- falsification requires detecting every one-edge change, even if it violates
  the reachability, connectivity or two-command distinguishability guarantees."""
