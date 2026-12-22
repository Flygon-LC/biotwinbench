"""Pack distinguishing experiments for a learned machine, without simulator access."""

from collections import deque
from random import Random


def _advance(rows, change, state, a):
    i, symbol, target = change
    return target if i == state and symbol == a else rows[state][a]


def _witness(bits, rows, state, rival, change):
    # Find the shortest *future* word that separates two current trajectories.
    queue = deque([(state, rival, [])])
    seen = {(state, rival)}
    while queue:
        i, j, path = queue.popleft()
        for a, u in enumerate(rows[i]):
            v = _advance(rows, change, j, a)
            if bits[u] != bits[v]:
                return path + [a]
            if (u, v) not in seen:
                seen.add((u, v))
                queue.append((u, v, path + [a]))
    return None


def design(model):
    """Test all single redirections. A run can expose many faults at once."""
    rows, bits = model["next"], model["bits"]
    rng = Random(1)
    changes = [
        (i, a, v)
        for i, row in enumerate(rows)
        for a, u in enumerate(row)
        for v in range(len(rows))
        if v != u
    ]
    for _ in range(32):
        rng.shuffle(changes)
        remaining = dict.fromkeys(changes, 0)
        tests, forecasts = [], []
        for _ in range(6):
            state = 0
            remaining = dict.fromkeys(remaining, 0)
            word, readings = [], []
            while len(word) < 48:
                # Prefer faults at the current state or ones whose trajectory
                # has diverged but whose display still agrees.
                eligible = [
                    c for c, j in remaining.items() if c[0] == state or j != state
                ]
                path = None
                for c in eligible or remaining:
                    path = _witness(bits, rows, state, remaining[c], c)
                    if path:
                        break
                if not path or len(word) + len(path) > 48:
                    path = [rng.randrange(3)]
                for a in path:
                    word.append(a)
                    state = rows[state][a]
                    readings.append(bits[state])
                    keep = {}
                    for c, j in remaining.items():
                        k = _advance(rows, c, j, a)
                        if bits[k] == bits[state]:
                            keep[c] = k
                    remaining = keep
            tests.append(word)
            forecasts.append(readings)
        if not remaining and len(set(map(tuple, tests))) == len(tests):
            return {"model": model, "tests": tests, "forecast": forecasts}
    raise ValueError("Could not pack mutation tests")
