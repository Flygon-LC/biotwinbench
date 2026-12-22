"""Dimensionless telomere discovery cases with observable, but latent-basis-free, answers.

The two simulators use private state-specific laws. The corresponding decoders
fit arbitrary operators in the coordinates of public observations. Neither
decoder needs to reconstruct (or even be given) the simulator's latent basis.
"""

import math
from itertools import product
from operator import mul
from random import Random

from . import Case


class _Underdetermined(ValueError):
    pass


def _fit(x, y):
    """Multiple right hand sides. Reject deficient or inconsistent panels."""
    aug = [[*a, *b] for a, b in zip(x, y, strict=True)]
    if not x or len(x) < len(x[0]):
        raise _Underdetermined("Too few calibration rows")
    n = len(x[0])
    for k in range(n):
        j = max(range(k, len(aug)), key=lambda i: abs(aug[i][k]))
        if abs(aug[j][k]) < 1e-7:
            raise _Underdetermined("Deficient calibration")
        aug[k], aug[j] = aug[j], aug[k]
        pivot = aug[k][k]
        row = aug[k] = [v / pivot for v in aug[k]]
        for i, target in enumerate(aug):
            if i != k:
                scale = target[k]
                aug[i] = [v - scale*w for v, w in zip(target, row)]
    if any(abs(v) > 1e-8 for row in aug[n:] for v in row[n:]):
        raise _Underdetermined("Inconsistent calibration")
    return [row[n:] for row in aug[:n]]


def _matmul(a, b):
    if len(b) == 4:
        cols = list(zip(*b))
        return [[i*x + j*y + k*z + l*w for x, y, z, w in cols] for i, j, k, l in a]
    cols = list(zip(*b))
    return [[sum(map(mul, row, col)) for col in cols] for row in a]


def _sum(*matrices):
    return [[sum(col) for col in zip(*rows)] for rows in zip(*matrices)]


def _trace(a):
    return sum(row[i] for i, row in enumerate(a))


def _chain(operators, word):
    matrix = operators[word[0]]
    for symbol in word[1:]:
        matrix = _matmul(matrix, operators[symbol])
    return _trace(matrix)


# D1. Hidden paired ends on a ring. The simulator uses raw path counts.
_FILTERS = {"*": (0, 1, 2, 3), "L": (1, 3), "R": (2, 3), "X": (1, 2)}


def _run_filter(matrices, limit):
    size = 4 * (limit + 1)
    out = [[0] * size for _ in range(size)]
    for streak in range(limit+1):
        for mark, block in enumerate(matrices):
            length = streak
            for short in (mark & 1, mark & 2):
                length = length + 1 if short else 0
                if length > limit:
                    break
            else:
                for i, row in enumerate(block):
                    for j, val in enumerate(row):
                        out[4*streak+i][4*length+j] += val
    return out


def _ring_private(law, words):
    total = {s: _sum(*m) for s, m in law.items()}
    count = {s: _sum(m[1], m[2], m[3], m[3]) for s, m in law.items()}
    squares = {s: _sum(count[s], m[3], m[3]) for s, m in law.items()}
    guards = [{s: _run_filter(m, k) for s, m in law.items()} for k in (1, 2)]
    results = []
    for word in words:
        mass, one, two = total[word[0]], count[word[0]], squares[word[0]]
        for s in word[1:]:
            cross = _matmul(one, count[s])
            two = _sum(_matmul(two, total[s]), cross, cross, _matmul(mass, squares[s]))
            one = _sum(_matmul(one, total[s]), _matmul(mass, count[s]))
            mass = _matmul(mass, total[s])
        z = _trace(mass)
        mean = _trace(one)/z
        results.append(dict(mean=mean, variance=_trace(two)/z-mean*mean,
                            isolated=_chain(guards[0], word)/z, no_triple=_chain(guards[1], word)/z))
    return results


def _observable_pairs(data):
    # The two-site counts factor into arbitrary boundary rows and columns.
    # Full rank makes both invertible, so inserting any gate between them
    # identifies its matrix up to one COMMON similarity transformation.
    rows = {word: count for word, count in data["open"]}
    left = sorted({w[:2] for w in rows if len(w) == 4})
    right = sorted({w[2:] for w in rows if len(w) == 4})
    tokens = sorted({w[2:4] for w in rows if len(w) == 6})
    x = [[rows[l+r] for r in right] for l in left]
    y = [[rows[l+token+r] for token in tokens for r in right] for l in left]
    result = _fit(x, y)
    ops = {t: [row[i:i+4] for row in result] for t, i in zip(tokens, range(0, len(y[0]), 4))}
    pairs = {}
    for s in set(data["query"]):
        all_, left, right, xor = (ops[s+f] for f in "*LRX")
        blocks = [[[0.0]*4 for _ in range(4)] for _ in range(4)]
        for i, j in product(range(4), repeat=2):
            joint = (left[i][j] + right[i][j] - xor[i][j])/2
            blocks[3][i][j] = joint
            blocks[2][i][j] = right[i][j] - joint
            blocks[1][i][j] = left[i][j] - joint
            blocks[0][i][j] = all_[i][j] - joint - xor[i][j]
        pairs[s] = blocks
    return pairs


def _decode_ring(data):
    pairs = _observable_pairs(data)
    word = data["query"]
    # Coefficients through degree two of the counting polynomial at 1
    # give the first two factorial moments, including all cross terms.
    p = [[int(i == j) for j in range(4)] for i in range(4)]
    a = b = [[0]*4 for _ in range(4)]
    for s in word:
        g, l, r, d = pairs[s]
        base, derivative = _sum(g, l, r, d), _sum(l, r, d, d)
        b = _sum(_matmul(b, base), _matmul(a, derivative), _matmul(p, d))
        a = _sum(_matmul(a, base), _matmul(p, derivative))
        p = _matmul(p, base)
    z = _trace(p)
    mean = _trace(a)/z

    # The two-bit patterns have explicit transitions between trailing-run
    # lengths. Enforce closure for BOTH that memory and the hidden state.
    def guard(s, limit):
        g, l, r, d = pairs[s]
        zero = [[0]*4 for _ in range(4)]
        if limit == 1:
            blocks = [(_sum(g, l), r), (g, r)]
        else:
            blocks = [(_sum(g, l), r, d), (_sum(g, l), r, zero), (g, r, zero)]
        return [[v for block in strip for v in block[i]] for strip in blocks for i in range(4)]

    return dict(mean=mean, variance=2*_trace(b)/z+mean-mean**2,
                isolated=_chain({s: guard(s, 1) for s in pairs}, word)/z,
                no_triple=_chain({s: guard(s, 2) for s in pairs}, word)/z)


def _ring_case(rng):
    law = {s: [[[rng.randint(1, scale) for _ in range(4)] for _ in range(4)]
               for scale in (30, 11, 9, 4)] for s in "abc"}
    start = [[rng.randint(1, 12) for _ in range(4)]]
    end = [[rng.randint(1, 12)] for _ in range(4)]
    gates = {s+f: _sum(*(law[s][m] for m in marks)) for s in law for f, marks in _FILTERS.items()}
    open_counts = []
    for l, r in product(rng.sample(list(gates), 4), rng.sample(list(gates), 4)):
        row, col = _matmul(start, gates[l]), _matmul(gates[r], end)
        open_counts.append([l+r, _matmul(row, col)[0][0]])
        for gate, matrix in gates.items():
            open_counts.append([l+gate+r, _matmul(_matmul(row, matrix), col)[0][0]])
    rng.shuffle(open_counts)
    words = ["".join(rng.choices("abc", k=n)) for n in (3, 4, 6, 8, 9, 11, 46)]
    data = {"open": open_counts, "query": words[-1]}
    recovered = _decode_ring(data)
    *panel, values = _ring_private(law, words)
    data["checks"] = list(map(list, zip(words, panel)))

    def features(w):
        return [len(w), w.count("a"), w.count("b"), sum(x != y for x, y in zip(w, w[1:]+w[0]))]

    n = 2*len(words[-1])
    p = values["mean"]/n
    shortcut = {"variance": n*p*(1-p), "isolated": (1-p*p)**n, "no_triple": (1-p**3)**n}
    return Case(
        "telo_d1", "L0_molecular_machinery",
        "Discover a dimensionless telomere exchange process. A site contributes an ordered pair "
        "of ends, each ordinary or short. At each step a,b,c name three different fixed laws. "
        "A law assigns arbitrary nonnegative multiplicities to transitions among at most four "
        "hidden states, jointly with the emitted pair. Count paths with multiplicities multiplied "
        "along their length, summing over all compatible states and emissions. In open counts "
        "there are also unknown fixed entrance multiplicities on the first state and exit "
        "multiplicities on the last. Each row is [record,count]. Read a record in two-character "
        "tokens, one per site. After each law letter comes a filter. * accepts every pair, L "
        "requires a short left end, R a short right end and X exactly one short end. "
        "On a ring use the same laws with no filters or entrance/exit factors. Require the final "
        "hidden state to equal the starting one and sum over all starting states. The first "
        "position is fixed. Normalize by the total ring count. Checks give short example rings "
        "and their statistics. Predict the 46-site query ring. Report mean and population "
        "variance of the number of short ends, probability isolated of no adjacent short ends "
        "and probability no_triple of no three consecutive short ends. Scan left then right "
        "at each site and include all runs wrapping across the end.",
        data, values, {k: 1e-5 if k in ("mean", "variance") else 2e-7 for k in values},
        recovered, shortcut, [(features(w), v) for w, v in data["checks"]], features(words[-1]),
        ["Synthetic cyclic extension of TeloBench telo_x3 and telo_x19."],
    )


# D2. A type-dependent, ordered branching process. Missing slots are
# separate from terminal ordinary ends and can change adjacency statistics.
_EMPTY = (1, 0, 0, 0, 0, 0, 0, 1)


def _join(a, b):
    ea, ma, qa, fa, la, ja, ca, za = a
    eb, mb, qb, fb, lb, jb, cb, zb = b
    return (ea*eb, ma+mb, qa+qb+2*ma*mb, fa+ea*fb, lb+eb*la,
            ja*eb+ea*jb+fa*lb, ca+cb+(1-ea-la)*(1-eb-fb), za*zb)


def _average(weights, rows):
    return [math.fsum(map(mul, weights, column)) for column in zip(*rows)]


def _tree_private(mix, probe, laws, data, depth):
    tips = [[(0, 1, 1, p, 1-p, 0, 0, 1-p) for p in probe[name]] for name in data["tips"]]
    for layer in reversed(data["layers"][:depth]):
        prior = []
        for pulse, left, right in layer:
            pairs = [_join(a, b) for a in [_EMPTY, *tips[left]] for b in [_EMPTY, *tips[right]]]
            prior.append([_average(law, pairs) for law in laws[pulse]])
        tips = prior
    e, m, q, f, _, j, c, z = _average(mix[data["source"]], tips[0])
    return dict(empty=e, mean=m, variance=q-m*m, first_short=f/(1-e), sl_bookends=j/(1-e),
                sl_neighbors=c, clear=z)


def _decode_tree(data):
    # Three founder mixtures give three coordinates for ANY terminal
    # observable. The missing-child coordinate makes the operator bilinear.
    # A full-rank design rules out a lower-dimensional mixture space.
    by_pulse = {}
    for pulse, l, r, y in data["forks"]:
        x, targets = by_pulse.setdefault(pulse, ([], []))
        x.append([a*b for a in [1, *data["probe"][l]] for b in [1, *data["probe"][r]]])
        targets.append(y)
    operators = {p: _fit(x, y) for p, (x, y) in by_pulse.items()}

    # Each column is (observable for an absent slot, three mixture means).
    zero, one = [0]*4, [1]*4

    def end(name):
        short = [0, *data["probe"][name]]
        long = [0, *(1-p for p in data["probe"][name])]
        empty = [1, 0, 0, 0]
        return empty, [0, 1, 1, 1], zero, short, long, zero, zero, [1, *long[1:]]

    def contract(kernel, x, y):
        # Compute mixture averages of products over the ordered fork.
        z = [a*b for a in x for b in y]
        return [z[0], *_average(z, kernel)]

    def node(pulse, left, right):
        def apply(*terms):
            return [sum(v) for v in zip(*(contract(operators[pulse], x, y) for x, y in terms))]

        e, n, factorial, head, tail, both, count, clear = left
        f, m, second, front, back, twin, pairs, clean = right
        end_short = [1-a-b for a, b in zip(e, tail)]
        start_long = [1-a-b for a, b in zip(f, front)]
        return (
            apply((e, f)), apply((n, one), (one, m)),
            apply((factorial, one), (one, second), (n, m), (n, m)),
            apply((head, one), (e, front)), apply((one, back), (tail, f)),
            apply((both, f), (e, twin), (head, back)),
            apply((count, one), (one, pairs), (end_short, start_long)), apply((clear, clean)),
        )

    state = [end(name) for name in data["tips"]]
    for layer in reversed(data["layers"]):
        state = [node(pulse, state[l], state[r]) for pulse, l, r in layer]
    empty, mean, fac, head, _, joint, count, clear = [v[data["source"]+1] for v in state[0]]
    return dict(empty=empty, mean=mean, variance=fac+mean*(1-mean), first_short=head/(1-empty),
                sl_bookends=joint/(1-empty), sl_neighbors=count, clear=clear)


def _normalize(weights):
    total = sum(weights)
    return [w/total for w in weights]


def _tree_case(rng):
    mix = [_normalize([rng.randint(10, 15) if i == j else rng.randint(1, 3) for j in range(3)])
           for i in range(3)]
    probes = {str(i): [rng.randint(3, 97)/100 for _ in mix] for i in range(10)}
    laws = {}
    for pulse in "abc":
        laws[pulse] = [
            _normalize([rng.randint(1, (30, 10, 4)[int(i>0)+int(j>0)])
                        for i, j in product(range(4), repeat=2)]) for _ in mix
        ]
    data = {
        "probe": {name: [math.fsum(map(mul, row, p)) for row in mix] for name, p in probes.items()},
        "forks": [], "source": rng.randrange(3), "tips": rng.sample(list(probes), 3),
        "layers": [[[rng.choice("abc"), rng.randrange(3), rng.randrange(3)] for _ in range(3)]
                   for _ in range(28)],
    }
    for pulse, laws_by_state in laws.items():
        for a, b in rng.sample(list(product(probes, repeat=2)), 30):
            passed = [u*v for u in [1, *probes[a]] for v in [1, *probes[b]]]
            conditional = [math.fsum(map(mul, row, passed)) for row in laws_by_state]
            data["forks"].append([pulse, a, b, [math.fsum(map(mul, row, conditional)) for row in mix]])
    rng.shuffle(data["forks"])
    recovered = _decode_tree(data)
    values = _tree_private(mix, probes, laws, data, len(data["layers"]))
    data["checks"] = [[d, _tree_private(mix, probes, laws, data, d)] for d in (1, 2, 3, 5, 6, 8)]

    # Keep the correct marginals at each hidden type but decorrelate sisters.
    independent = {}
    for pulse, family in laws.items():
        independent[pulse] = []
        for row in family:
            left = [sum(row[i:i+4]) for i in range(0, 16, 4)]
            right = [sum(row[j::4]) for j in range(4)]
            independent[pulse].append([a*b for a in left for b in right])
    shortcut = _tree_private(mix, probes, independent, data, len(data["layers"]))

    def features(depth):
        codes = [s for layer in data["layers"][:depth] for s, _, _ in layer]
        return [depth, codes.count("a"), codes.count("b")]

    return Case(
        "telo_d2", "L3_cellular_fate_ecm",
        "Discover a synthetic telomere branching law. Each tip has one of at most three "
        "hidden types. At a fork the pulse letter and parent type determine a fixed arbitrary "
        "joint distribution for two ordered slots. Each slot is absent or contains a new "
        "tip of some type. Given those outcomes each subtree evolves independently. At a "
        "terminal tip, a named probe marks its end short with a fixed probability specific "
        "to that probe and type, otherwise ordinary. Every calibration vector gives population "
        "probabilities for the same three unknown founder mixtures, in order. Probe vectors "
        "give the probability of short on the founder itself. A forks row [pulse,left probe,"
        "right probe,vector] gives the probability after just one fork that ALL present slots "
        "test short on their designated probes, including success for two absences. "
        "Use the full layers program from top to bottom starting with one founder drawn from "
        "mixture source in control state 0. A layer indexed by control state gives [pulse, "
        "left child control state, right child control state]. At the bottom use tips indexed "
        "by control state for probe names. Indices are zero-based. Missing slots contribute "
        "nothing to the ordered terminal sequence, read left subtree before right at each "
        "fork. Report probability empty, mean and population variance of sequence length, "
        "probability clear of no short end (including empty), and expected count sl_neighbors "
        "of adjacent short-then-ordinary pairs, all unconditional. Conditional on a nonempty "
        "sequence report probabilities first_short that the first end is short and sl_bookends "
        "that the first is short and the last ordinary. Checks [depth,statistics] truncate "
        "to the first depth layers with the same tips rule. Values have floating point precision.",
        data, values, {k: 1e-5 if k in ("variance", "mean", "sl_neighbors") else 2e-7 for k in values},
        recovered, shortcut, [(features(d), y) for d, y in data["checks"]], features(len(data["layers"])),
        ["Synthetic extension of TeloBench telo_x21 and OntogenyBench ont_18."],
    )


def cases(seed: int) -> list[Case]:
    output = []
    for make in (_ring_case, _tree_case):
        rng = Random(f"discovery:{seed}:{make.__name__}")
        for _ in range(32):
            try:
                case = make(rng)
            except _Underdetermined:
                continue
            if all(abs(v-case.recovered[k]) < case.tolerances[k]/20 for k, v in case.values.items()):
                output.append(case)
                break
        else:
            raise ValueError(f"Failed to draw a well-conditioned {make.__name__} panel")
    return output
