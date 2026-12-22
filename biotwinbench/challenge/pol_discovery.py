"""Synthetic discovery tasks. Solvers depend on public observations and model classes only.

D1. Each orientation contributes rank at most four to the prefix/suffix
response table. Rank 16 of their sum certifies independent row and column
spaces. In that basis the mixed table relative to the sum acts by the
four orientation probabilities, each with multiplicity four. Projecting
onto the leading eigenspace selects the direct block. In this same basis
each transformed reading permutes the four weights, so its average trace
on the direct block identifies the corresponding weight. The data also
certify invertible mixing and a full rank-four clean table. In clean
coordinates, appending a symbol acts linearly on the four suffix readings.

D2. Folding onto clock residues samples a probability generating function
at roots of unity. Ratios of repeated passages cancel arbitrary clock jitter.
A six-state transient law has numerator and denominator degrees at most six.
Every nonzero gate transform can be divided out. The pointwise product
for counts 7 and 2 divided by the square for count 4 leaves one passage.
Full column rank in the real interpolation equations certifies uniqueness.
Both rank arguments concern exact measurements. Draws undergo a numerical
replay check using only the public rounded values.
"""

import cmath
import math
import random
from itertools import product

from . import Case


def _transpose(a):
    return list(map(list, zip(*a, strict=True)))


def _mul(a, b):
    columns = _transpose(b)
    return [[sum(x * y for x, y in zip(row, c)) for c in columns] for row in a]


def _linear(a, b):
    """Solve a full-column-rank, possibly overdetermined system with multiple RHS."""
    n = len(a[0])
    rows = [x + y for x, y in zip(a, b, strict=True)]
    for j in range(n):
        r = max(range(j, len(rows)), key=lambda i: abs(rows[i][j]))
        rows[j], rows[r] = rows[r], rows[j]
        if abs(rows[j][j]) < 1e-9:
            raise ValueError("Unidentified response")
        pivot = [v / rows[j][j] for v in rows[j]]
        for i, row in enumerate(rows):
            if i != j:
                rows[i] = [v - row[j] * w for v, w in zip(row, pivot)]
        rows[j] = pivot
    return [r[n:] for r in rows[:n]]


def _basis(keys, value, n):
    a = [[value(i + j) for j in keys] for i in keys]
    left, right = keys[:], keys[:]
    for k in range(n):
        _, i, j = max((abs(a[i][j]), i, j) for i in range(k, len(a)) for j in range(k, len(a)))
        a[k], a[i] = a[i], a[k]
        left[k], left[i] = left[i], left[k]
        right[k], right[j] = right[j], right[k]
        for row in a:
            row[k], row[j] = row[j], row[k]
        if abs(a[k][k]) < 1e-4:
            raise ValueError("Insufficient rank margin")
        for i in range(k + 1, len(a)):
            ratio = a[i][k] / a[k][k]
            for j in range(k + 1, len(a)):
                a[i][j] -= ratio * a[k][j]
    return left[:n], right[:n]


def _words(upto):
    return ["".join(w) for n in range(upto + 1) for w in product("XY", repeat=n)]


def _orient(w):
    swap = w.translate(str.maketrans("XY", "YX"))
    return (w, w[::-1], swap, swap[::-1])


def _readouts(query, weights, evaluate):
    result = dict(zip(("direct", "reverse", "swap", "both"), weights))
    for i, word in enumerate(query):
        outputs = list(map(evaluate, _orient(word)))
        result[f"clean{i}"] = outputs[0]
        result[f"bulk{i}"] = sum(w * v for w, v in zip(weights, outputs))
    return result


def solve_duplex(data):
    y = data["readings"]
    pooled = {w: sum(y[v] for v in _orient(w)) for w in y}
    left, right = _basis(_words(4), pooled.__getitem__, 16)
    h = [[pooled[l + r] for r in right] for l in left]
    reps = []
    for g in range(4):
        observed = [[y[_orient(l + r)[g]] for r in right] for l in left]
        reps.append(_linear(h, observed))
    proj = reps[0]
    # Repeated squaring isolates the strictly largest block without
    # requiring the relative order or separation of the other weights.
    for _ in range(32):
        square = _mul(proj, proj)
        norm = sum(row[i] for i, row in enumerate(square)) / 4
        new = [[v / norm for v in row] for row in square]
        if max(abs(v-u) for a, b in zip(proj, new) for v, u in zip(a, b)) < 1e-10:
            break
        proj = new
    weights = [sum(row[i] for i, row in enumerate(_mul(proj, m))) / 4 for m in reps]
    mix = [[weights[i ^ j] for j in range(4)] for i in range(4)]
    coeff = _linear(mix, [[1.], [0.], [0.], [0.]])
    direct = {w: sum(c[0] * y[v] for c, v in zip(coeff, _orient(w))) for w in y}
    p, s = _basis(_words(3), direct.__getitem__, 4)
    h = [[direct[l + r] for r in s] for l in p]
    moves = {a: _linear(h, [[direct[l + a + r] for r in s] for l in p]) for a in "XY"}
    last = _linear(h, [[direct[l]] for l in p])

    def evaluate(word):
        state = [[direct[r] for r in s]]
        for letter in word:
            state = _mul(state, moves[letter])
        return _mul(state, last)[0][0]

    return _readouts(data["query"], weights, evaluate)


def _rotations(rng):
    # Plane rotations preserve information over long extrapolations.
    pairs = list(product(range(4), repeat=2))
    rng.shuffle(pairs)
    return [(i, j, math.cos(t), math.sin(t))
            for i, j in pairs if i < j for t in [rng.uniform(-3., 3.)]]


def _duplex(rng):
    start, end = [[rng.uniform(-1., 1.) for _ in range(4)] for _ in range(2)]
    maps = {a: _rotations(rng) for a in "XY"}
    faults = [rng.uniform(.075, .16) for _ in range(3)]
    weights = [1 - math.fsum(faults), *faults]
    states = {"": start}

    def observe(word):
        if word not in states:
            v = states[word[:-1]][:]
            for i, j, c, s in maps[word[-1]]:
                v[i], v[j] = c * v[i] - s * v[j], s * v[i] + c * v[j]
            states[word] = v
        return math.fsum(a * b for a, b in zip(states[word], end))

    readings = {}
    for word in _words(8):
        readings[word] = round(math.fsum(w * observe(v) for w, v in zip(weights, _orient(word))), 14)
    query = ["".join(rng.choices("XY", k=n)) for n in (13, 19, 24, 33)]
    query.append(query[0][::-1])
    for word in query:
        for v in _orient(word):
            for i in range(9, len(v) + 1):
                observe(v[:i])
    data = {"readings": readings, "query": query}
    gold = _readouts(query, weights, observe)

    def profile(w):
        return [w.count("X"), w.count("Y"), w.count("XX"), w.count("YX"), w.count("YY")]
    train = [(profile(w), {"bulk0": y, "bulk4": readings[w[::-1]]}) for w, y in readings.items()]
    return Case(
        "pol_d1", "L0_molecular_machinery",
        "Discover duplex transport from a synthetic population scanner. Each word begins with "
        "the same hidden real state of dimension at most four. A symbol applies its own fixed "
        "linear transformation in reading order. The terminal signal is a fixed signed linear "
        "contrast. Before reading, the scanner sometimes reverses the whole word, sometimes "
        "exchanges X and Y everywhere, and sometimes does both. These errors can be correlated. "
        "The four joint fractions are constant with unchanged orientation strictly most common. "
        "readings maps words (including empty reset) to scanner population means accurate to "
        "1e-13. Recover the four fractions direct, reverse only, swap only, both. For each query "
        "word i (from zero) predict clean{i} without scanner errors and bulk{i} with them.",
        data, gold, {k: 2e-5 for k in gold}, solve_duplex(data),
        {f"clean{i}": gold[f"bulk{i}"] for i in range(len(query))},
        train, profile(query[0]), ["Synthetic duplex transport inspired by PolFidelityBench pol_x15."],
    )


# Per-tick forward simulation for the generator. A successful passage
# resets the next phase to state 0. Waiting states count age since arrival.
def _clock_kernel(service, repeats, window):
    n = len(service)
    transitions = []
    for block in range(repeats):
        for i, (stay, done) in enumerate(service):
            transitions.append(((block * n + i, stay), (block * n + (i + 1) % n, 1 - stay - done),
                                ((block + 1) * n, done)))
    transitions.extend([((n * repeats + j + 1, 1.),) for j in range(window)])
    transitions.append(transitions[0])
    return transitions


def _paired_chain(service, horizon, left, right):
    a = _clock_kernel(service, 1, left)
    b = _clock_kernel(service, 2, right)
    states = {(0, 0): 1.}
    elapsed = total = 0.
    for tick in range(1, horizon + 1):
        nxt = {}
        for (i, j), prob in states.items():
            for u, p in a[i]:
                for v, q in b[j]:
                    mass = prob * p * q
                    if u >= len(service) and v >= 2 * len(service):
                        total += mass
                        elapsed += tick * mass
                    else:
                        nxt[u, v] = nxt.get((u, v), 0.) + mass
        states = nxt
    return total, elapsed / total


def _service_law(service):
    live = [1.] + [0.] * (len(service) - 1)
    masses = [0.]
    for _ in range(1000):
        if math.fsum(live) < 1e-17:
            return masses
        masses.append(math.fsum(p * done for p, (_, done) in zip(live, service)))
        nxt = [0.] * len(live)
        for i, (p, (stay, done)) in enumerate(zip(live, service)):
            nxt[i] += p * stay
            nxt[(i + 1) % len(live)] += p * (1 - done - stay)
        live = nxt
    raise ValueError("Service tail did not converge")


def _folded(law, jitter, count, width):
    period = len(jitter)
    phase = [math.fsum(law[i::period]) for i in range(period)]
    dist = jitter
    for _ in range(count):
        dist = [math.fsum(p * dist[(j - i) % period] for i, p in enumerate(phase)) for j in range(period)]
    return [math.fsum(dist[(j + k) % period] for k in range(width)) for j in range(period)]


def _timing_law(data):
    # The clock period samples the transfer function on a finite cyclic group.
    samples = [(1., 1.)]
    predictions = [[], []]
    for panel in data["clocks"]:
        period = panel["period"]
        for k in range(1, (period + 1) // 2):
            z = cmath.exp(2j * math.pi * k / period)
            signal = {}
            for n, width, readings in panel["measurements"]:
                gate = sum(z**(-j) for j in range(width))
                signal[n] = sum(v * z**j for j, v in enumerate(readings)) / gate
            if abs(signal[4]) < 1e-5:
                raise ValueError("Insufficient signal")
            f = signal[7] * signal[2] / signal[4]**2
            samples.append((z, f))
            if period == data["gate"][0]:
                _, count, width, start = data["gate"]
                value = signal[2] * f**(count - 2) * sum(z**(-start - j) for j in range(width))
                predictions[0].append(value)
                predictions[1].append(value / z)

    a, b = [], []
    for z, f in samples:
        powers = [z**j for j in range(1, 7)]
        coefs = powers + [-f * v for v in powers]
        a += [[c.real for c in coefs], [c.imag for c in coefs]]
        b += [[f.real], [f.imag]]
    solution = [row[0] for row in _linear(a, b)]
    num, den = [0.] + solution[:6], [1.] + solution[6:]
    law = [0.]
    for n in range(1, max(13, data["horizon"] + 1)):
        law.append((num[n] if n < len(num) else 0.) - sum(
            den[j] * law[n-j] for j in range(1, min(n, 6) + 1)))
    # Differentiate the rational generating function at 1 where its value is 1.
    mean = sum(j * (x - y) for j, (x, y) in enumerate(zip(num, den))) / sum(den)
    gates = [(data["gate"][2] + 2 * sum(v.real for v in row)) / data["gate"][0] for row in predictions]
    return law, mean, gates


def _pair_renewal(law, horizon, left, right, restart=True):
    # Given the two next readiness times, advance only the lane expiring
    # first. Ignore schedules beyond the horizon as they cannot yield a match.
    double = [sum(law[j] * law[i - j] for j in range(i)) for i in range(horizon + 1)]
    schedule = [[law[i] * mass for mass in double] for i in range(horizon + 1)]
    total = elapsed = 0.
    for i in range(1, horizon + 1):
        for j in range(1, horizon + 1):
            p = schedule[i][j]
            if i + left < j:
                if restart:
                    for t in range(i + left + 1, horizon + 1):
                        schedule[t][j] += p * law[t - i - left]
            elif j + right < i:
                if restart:
                    for t in range(j + right + 1, horizon + 1):
                        schedule[i][t] += p * double[t - j - right]
            else:
                total += p
                elapsed += p * max(i, j)
    return total, elapsed / total


def solve_clocks(data):
    law, mean, gates = _timing_law(data)
    prob, tick = _pair_renewal(law, data["horizon"], *data["windows"])
    return dict(gate=gates[0], adjacent=gates[1], mean=mean, tail12=1 - sum(law[:13]), match=prob, tick=tick)


def _clocks(rng):
    service = [(rng.uniform(.04, .12), rng.uniform(.52, .65) if i == 0 else rng.uniform(.07, .28))
               for i in range(6)]
    law = _service_law(service)
    h = rng.randint(16, 30)
    windows = [rng.randrange(3), rng.randrange(3)]
    query = [rng.choice([7, 9, 11]), rng.choice([3, 5, 6]), rng.randint(2, 5), rng.randrange(7)]
    data = {"clocks": [], "horizon": h, "windows": windows, "gate": query}
    train = []
    for period in (7, 9, 11):
        jitter = [rng.uniform(.1, .9) for _ in range(period)]
        jitter[rng.randrange(period)] += 2 * math.fsum(jitter)
        jitter = [p / math.fsum(jitter) for p in jitter]
        readings = []
        for count in (2, 4, 7):
            width = rng.choice([w for w in range(2, period) if math.gcd(w, period) == 1])
            bins = [round(x, 14) for x in _folded(law, jitter, count, width)]
            readings.append([count, width, bins])
            train += [([period, count, width, j], {"gate": v, "adjacent": bins[(j+1) % period]})
                      for j, v in enumerate(bins)]
        data["clocks"].append({"period": period, "measurements": readings})
        if period == query[0]:
            values = _folded(law, jitter, query[1], query[2])
            gate, adjacent = values[query[3]], values[(query[3] + 1) % period]
    match, tick = _paired_chain(service, h, *windows)
    gold = dict(gate=gate, adjacent=adjacent, mean=math.fsum(i * p for i, p in enumerate(law)), tail12=math.fsum(law[13:]),
                match=match, tick=tick)
    no_retry, first_tick = _pair_renewal(law, h, *windows, restart=False)
    return Case(
        "pol_d2", "L0_molecular_machinery",
        "Recover a synthetic editing delay from asynchronous scanners. A passage takes a positive "
        "integer number of ticks until absorption in a time-homogeneous Markov chain with at most "
        "six transient states. Every passage starts afresh from the same initial distribution. "
        "All passages are independent and finish almost surely. Each clock measures the sum of n "
        "consecutive passages plus ONE independent integer timing offset. Its unknown offset law "
        "is shared across n for that clock only. Each measurement is [n, width, readings]. Entry j "
        "(zero-based) is the probability that the shifted sum modulo period falls in the width "
        "consecutive residues beginning at j, wrapping around. Absolute rounding error <=1e-13. "
        "Predict gate for [period,n,width,j] given under gate and adjacent for the same window "
        "shifted to start at j+1 modulo period. Give mean duration of one passage and "
        "tail12 (probability one passage exceeds 12 ticks). Finally remove scanner offsets. At time "
        "0 two lanes start independently, left running one passage per job and right running two "
        "in series per job. A job finishing at t stays ready through tick t plus that lane's window "
        "(windows listed left then right). Check for simultaneous readiness at every tick, "
        "including both endpoints. If unmatched at its final ready tick, that lane restarts a "
        "fresh job at that instant with no extra gap. Stop on the first match. Report match "
        "(probability by horizon inclusive) and tick (mean first match tick conditional on "
        "matching by horizon).",
        data, gold, {k: 2e-5 for k in gold}, solve_clocks(data),
        {"match": no_retry, "tick": first_tick}, train, query,
        ["Synthetic delayed edit model inspired by PolFidelityBench pol_x18."],
    )


def cases(seed: int) -> list[Case]:
    tasks = []
    for i, draw in enumerate((_duplex, _clocks), 1):
        rng = random.Random(f"{seed}:pol_d{i}")
        for _ in range(64):
            try:
                case = draw(rng)
            except ValueError:
                continue
            if all(abs(v - case.recovered[k]) <= case.tolerances[k] / 100 for k, v in case.values.items()):
                tasks.append(case)
                break
        else:
            raise ValueError(f"pol_d{i} lacks a well-conditioned draw")
    return tasks
