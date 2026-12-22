"""Learn a deterministic machine from short experiments with erased outputs."""

from itertools import combinations, product
from random import Random


def _conflict(left, right):
    """Find a continuation proving that two access paths reach different states."""
    if len(left) > len(right):
        left, right = right, left
    conflicts = (w for w, bit in left.items() if w in right and right[w] != bit)
    return next(conflicts, None)


def _distinguish(edge, candidates, evidence):
    """Select a short continuation that separates many candidate pairs."""
    pairs = list(combinations((evidence[s] for s in candidates), 2))

    def score(word):
        return sum(any(w in a and w in b and a[w] != b[w]
                       for w in (word[:1], word)) for a, b in pairs)

    if len(edge) <= 10:
        best = max(product(range(3), repeat=2), key=score)
        if score(best):
            return edge + best
    # Representatives can also be known apart from a longer shared suffix.
    witness = min((w for a, b in pairs for w, bit in a.items()
                   if w in b and b[w] != bit), key=len)
    if len(edge + witness) <= 12:
        return edge + witness
    return _unseen(candidates, evidence, set())


def _unseen(paths, evidence, covered):
    # A disagreement is guaranteed within two symbols. Prioritize tests
    # that have never been seen even under the current hypothesis.
    # Break ties in favor of paths with fewer observed continuations.
    options = ((path + w in covered, length, len(evidence[path]), path + w)
               for path in paths for length in range(3)
               for w in product(range(3), repeat=length)
               if w not in evidence[path] and len(path + w) <= 12)
    chosen = min(options, default=None)
    if chosen is None:
        raise ValueError("No separating experiment within the horizon")
    return chosen[-1]


def _shorter(path, states, targets):
    # With all representatives known, resolved transitions are exact.
    # Search them for a shortcut that leaves room for a two-command test.
    routes = {(): ()}
    queue = [()]
    for start in queue:
        for c in range(3):
            if start + (c,) in targets:
                dest = states[targets[start + (c,)]]
                if dest not in routes:
                    routes[dest] = routes[start] + (c,)
                    queue.append(dest)
    return routes.get(path, path)


def learn(packet, experiment):
    """Return a minimal Moore machine using public observations only."""
    rng = Random(173)
    size = packet["states"]
    evidence = {(): {(): packet["initial"]}}
    # Each representative is a word from reset. Require an observed
    # disagreement with every existing representative before adding one.
    states = [()]

    def probe(path):
        if len(path) > 12:
            raise ValueError("Access path exceeds the experiment horizon")
        # All traces have one erasure. Use the entire horizon and retain
        # observations for every split into access path and continuation.
        word = path + tuple(rng.choices(range(3), k=12 - len(path)))
        y = experiment(list(word))["y"]
        for i in range(13):
            row = evidence.setdefault(word[:i], {})
            for j in range(max(i, 1), 13):
                if y[j - 1] is not None:
                    row[word[i:j]] = y[j - 1]

    while True:
        count = len(states)
        targets = {}
        query = None
        for path in states:
            # Reserve one command for the edge and two for its witness.
            access = _shorter(path, states, targets) if count == size and len(path) > 9 else path
            for c in range(3):
                # Visit new branches before following long chains of
                # incidental observations from the padding.
                if query is not None and query not in evidence:
                    break
                edge = access + (c,)
                if edge in states:
                    targets[path + (c,)] = states.index(edge)
                    continue
                row = evidence.get(edge, {})
                matches = [i for i, s in enumerate(states)
                           if _conflict(row, evidence[s]) is None]
                if not matches:
                    targets[path + (c,)] = len(states)
                    states.append(edge)
                elif len(matches) == 1:
                    targets[path + (c,)] = matches[0]
                    if () not in row and query is None:
                        query = edge
                elif query is None:
                    query = _distinguish(edge, [states[i] for i in matches], evidence)
        if query is not None:
            probe(query)
            continue
        # New representatives may match previously resolved edges.
        if count != len(states):
            continue
        missing = next((s for s in states if () not in evidence[s]), None)
        if missing is not None:
            probe(missing)
            continue
        bits = [evidence[s][()] for s in states]
        rows = [[targets[s + (c,)] for c in range(3)] for s in states]
        # At the public state count, distinct representatives exhaust the
        # device. A unique compatible destination is then the true one.
        if len(states) == size:
            return {"bits": bits, "next": rows}
        query = _refine(evidence, states, targets, bits, rows)
        probe(query)


def _refine(evidence, states, targets, bits, rows):
    """Find an experiment that can falsify an incomplete hypothesis."""
    covered = set()
    for w, bit in evidence[()].items():
        i = 0
        path = []
        for k, c in enumerate(w):
            if len(w) - k <= 3:
                covered.add(states[i] + w[k:])
            i = rows[i][c]
            path.append(states[i])
        # Replay a suffix from a representative along a failing trace to
        # expose an edge whose presumed destination is wrong.
        if bits[i] != bit:
            for k, s in enumerate(path):
                suffix = w[k + 1:]
                if suffix not in evidence[s] and len(s + suffix) <= 12:
                    return s + suffix
    return _unseen(targets, evidence, covered)


def solve(packet, experiment):
    """Learn the machine and design prospective tests from it."""
    from .inquiry5_design import design

    return design(learn(packet, experiment))
