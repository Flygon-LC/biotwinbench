"""Anonymous checkpoint calibration and a single-file, free-endpoint ring forecast.

For an exact panel, summing over the third offset gives the missing diagonal
moments. The second moments fix harmonic amplitudes. The symmetrized thirds
give cosines of phase differences. The replay checks for a unique consistent
branch after removing translation and reflection, before restoring the origin.

In the forecast, a simultaneous set of moves has a unique matching if its
destinations are distinct (there is always a vacant site). A seam crossing
rotates the sorted order and contributes a permutation sign. Compensating
this sign allows exterior propagation of the surviving masses. Summing all
terminal minors uses a skew kernel with Pfaffian on a sorted subset equal
to the product of the discounts of its consecutive pairs. Expansion on
the first site cancels every nonadjacent pairing in pairs.
"""

import math
import random
from functools import lru_cache

from . import Case


def _measure(p):
    n = len(p)
    q = p * 2
    pair = [math.fsum(v * q[i+a] for i, v in enumerate(p)) / n for a in range(1, n//2 + 1)]
    triples = []
    for a in range(1, n//3 + 1):
        for b in range(a, (n-a)//2 + 1):
            v = math.fsum(x * (q[i+a] + q[i+b]) * q[i+a+b] for i, x in enumerate(p)) / (2*n)
            triples.append([a, b, round(v, 15)])
    return {"mean": round(math.fsum(p) / n, 15),
            "pairs": [round(v, 15) for v in pair], "triples": triples}


def _recover(data):
    n = data["sites"]
    mean = data["mean"]
    d = n // 2
    pair = [n * mean**2 - 2 * math.fsum(data["pairs"]), *data["pairs"], *reversed(data["pairs"])]
    lookup = {(a, b): v for a, b, v in data["triples"]}
    moments = [[0.] * n for _ in range(n)]
    for a in range(1, n):
        for b in range(1, n):
            if a != b:
                u, v = sorted((a, b))
                key = sorted((u, v-u, n-v))
                moments[a][b] = lookup[key[0], key[1]]
        same = (n * mean * pair[a] - math.fsum(moments[a])) / 2
        moments[a][a] = moments[a][0] = moments[0][a] = same
    moments[0][0] = n * mean * pair[0] - math.fsum(moments[0])

    angles = [math.tau*i/n for i in range(n)]
    cos, sin = list(map(math.cos, angles)), list(map(math.sin, angles))
    power = [math.fsum(x * cos[k*i % n] for i, x in enumerate(pair)) / n for k in range(n)]
    if min(power) < 1e-6:
        raise ValueError("Undersized harmonic")
    amp = list(map(math.sqrt, power))
    partial = {
        k: [(math.fsum(v * cos[i*k % n] for i, v in enumerate(row)),
             math.fsum(v * sin[i*k % n] for i, v in enumerate(row))) for row in moments]
        for k in (1, 2)
    }

    def relative(k, m):
        value = math.fsum(x * cos[i*m % n] - y * sin[i*m % n]
                          for i, (x, y) in enumerate(partial[k]))
        return value / (n*n * amp[k] * amp[m] * amp[k+m])

    # Work relative to harmonic one. Fix the phase reflection at two.
    def phase(k):
        value = relative(1, k)
        if abs(value) > .99998:
            raise ValueError("Phase too close to a turning point")
        return math.acos(value)

    candidates = [[0., 0., phase(1)]]
    for j in range(3, d+1):
        step = phase(j-1)
        test = relative(2, j-2)
        candidates = [b + [angle] for b in candidates for angle in (b[-1]+step, b[-1]-step)
                      if abs(math.cos(b[2]+b[j-2]-angle) - test) < 1e-5]
        if not candidates or len(candidates) > 8:
            raise ValueError("Unstable phase choices")
    # The two sums going past the top positive frequency pin the origin
    # up to whole sites. Other shifts change the wrapped phases.
    turn = phase(d)
    [phases] = [
        [angle + k * (t - 2*b[d]) / n for k, angle in enumerate(b)]
        for b in candidates for t in (turn, -turn)
        if abs(math.cos(b[2]+b[d-1]-b[d]+t) - relative(2, d-1)) < 1e-5
    ]
    p = [mean + 2 * math.fsum(amp[k] * math.cos(phases[k] + angles[i*k % n])
                               for k in range(1, d+1)) for i in range(n)]
    root = p.index(max(p))
    step = 1 if p[(root+1) % n] > p[root-1] else -1
    return [p[(root+step*i) % n] for i in range(n)]


def _sum(items):
    terms = list(items)
    if any(isinstance(x, complex) for x in terms):
        return complex(math.fsum(x.real for x in terms), math.fsum(x.imag for x in terms))
    return math.fsum(terms)


def _pf_eliminate(a):
    result = 1.
    n = len(a)
    for k in range(0, n, 2):
        pivot = max(range(k+1, n), key=lambda j: abs(a[k][j]))
        if pivot != k+1:
            result *= -1
            a[pivot], a[k+1] = a[k+1], a[pivot]
            for row in a:
                row[pivot], row[k+1] = row[k+1], row[pivot]
        scale = a[k][k+1]
        if not scale:
            return 0.
        result *= scale
        for i in range(k+2, n):
            for j in range(i+1, n):
                a[i][j] += (a[k][j]*a[k+1][i] - a[k][i]*a[k+1][j]) / scale
                a[j][i] = -a[i][j]
    return result


def _pf_expand(a):
    @lru_cache(None)
    def pf(indices):
        if not indices:
            return 1.
        return _sum((-1)**(i+1) * a[indices[0]][indices[i]] * pf(indices[1:i]+indices[i+1:])
                   for i in range(1, len(indices)))

    return pf(tuple(range(len(a))))


def _terminal(rows, discount, replay):
    n = len(rows)
    if replay:
        # Add one wedge involving all previous columns at each new site.
        acc = [0.] * n
        skew = [[0.] * n for _ in range(n)]
        for col in zip(*rows):
            for i in range(n):
                for j in range(i+1, n):
                    skew[i][j] += acc[i]*col[j] - acc[j]*col[i]
            acc = [discount * (s + v) for s, v in zip(acc, col)]
        return _pf_expand(skew)
    # Contract each row against the two geometric halves of the kernel.
    matrix = []
    for row in rows:
        skew = []
        left = right = 0.
        for v in row:
            skew.append(left)
            left = discount * (left + v)
        for i in reversed(range(len(row))):
            skew[i] -= right
            right = discount * (right + row[i])
        matrix.append([_sum(x*y for x, y in zip(skew, col)) for col in rows])
    return _pf_eliminate(matrix)


def _propagate(p, starts, turns, band, root, replay):
    n = len(p)
    rows = [[float(i == s) for i in range(n)] for s in starts]
    masked = None
    # Even population turns a wrap into an odd permutation.
    for t, step in enumerate(turns):
        phases = p[:]
        phases[-1 if step == 1 else 0] *= -root if step == 1 else -root.conjugate()
        for matrix in (rows, masked):
            if matrix is None:
                continue
            for k, row in enumerate(matrix):
                if replay:
                    seam = -1 if step > 0 else 0
                    carry = row[seam] * phases[seam]
                    for i in (range(n) if step > 0 else reversed(range(n))):
                        move = row[i] * phases[i]
                        row[i] = carry + row[i] * (1 - p[i])
                        carry = move
                else:
                    shift = [x * v for x, v in zip(row, phases)]
                    shifted = shift[-step:] + shift[:-step]
                    matrix[k] = [x * (1-v) + y for x, v, y in zip(row, p, shifted)]
        if band and t+1 == len(turns)//2:
            masked = [[-v if i in band else v for i, v in enumerate(row)] for row in rows]
    return rows, masked


def _forecast(p, starts, turns, band, discount, replay=False):
    ordinary, masked = _propagate(p, starts, turns, band, 1., replay)
    free = _terminal(ordinary, 1., replay)
    score = _terminal(ordinary, discount, replay)
    result = {"log_free": math.log(free), "span": score / free}
    if not band:
        return result
    omega = complex(-.5, math.sqrt(3) / 2)
    weighted, mixed = _propagate(p, starts, turns, band, omega, replay)
    mass = _terminal(weighted, 1., replay)
    odd = (free - _terminal(masked, 1., replay)) / 2
    span_odd = (score - _terminal(masked, discount, replay)) / 2
    mixed_odd = (_terminal(weighted, discount, replay) - _terminal(mixed, discount, replay)) / 2
    result["odd"] = odd / free
    result["winding"] = (free + 2 * (mass * omega.conjugate()).real) / (3 * free)
    result["joint"] = (span_odd + 2 * (mixed_odd * omega.conjugate()).real) / (3 * free)
    return result


def solve(data):
    p = _recover(data)
    return _forecast(p, data["starts"], data["turns"], data["band"], data["discount"], True)


def _features(starts, turns):
    return [len(starts), len(turns), sum(turns), min(b-a for a, b in zip(starts, starts[1:]))]


def _draw(rng):
    n = 41
    p = [rng.randint(2300, 7700) / 10000 for _ in range(n)]
    root = p.index(max(p))
    if sorted(p)[-1] - sorted(p)[-2] < .002 or abs(p[root-1] - p[(root+1) % n]) < .005:
        raise ValueError("Insufficient reference margin")
    step = 1 if p[(root+1) % n] > p[root-1] else -1
    p = [p[(root+step*i) % n] for i in range(n)]
    turns = rng.choices([-1, 1], weights=[3, 7], k=rng.randint(32, 42))
    starts = [4*i + rng.randrange(2) for i in range(10)]
    offset = rng.randrange(n)
    band = [(offset + i) % n for i in range(rng.randint(3, 7))]
    discount = rng.randint(87, 95) / 100
    data = dict(sites=n, starts=starts, turns=turns, band=band, discount=discount, **_measure(p))
    recovered = solve(data)
    values = _forecast(p, starts, turns, band, discount)
    train = []
    data["short"] = []
    for i, k in enumerate((2, 4, 6, 2, 6, 4, 6, 4)):
        initial = sorted(rng.sample(range(n), k))
        pattern = turns[:i+3]
        answers = {key: round(v, 11) for key, v in _forecast(p, initial, pattern, [], discount).items()}
        train.append((_features(initial, pattern), answers))
        data["short"].append([initial, pattern, answers])
    return Case(
        "pol_b1", "L0_molecular_machinery",
        "Synthetic polymerase traffic. A ring of sites 0 through sites-1 has fixed unknown move "
        "probabilities. The unique largest is at 0 and site 1 exceeds the last site. For calibration "
        "a probe at a site independently signals with that site's move probability. mean is its "
        "uniform-site response. pairs entry d-1 is the probability of two signals at offsets 0,d "
        "from a uniform origin. Each triples row [a,b,v] gives the probability v of three signals "
        "at offsets 0,a,a+b from a uniform origin. Each experiment uses one common fair random "
        "choice of clockwise or counterclockwise for all offsets. Calibration accuracy is 1e-13. "
        "Start one marker at each listed start. Each tick every marker independently moves by "
        "the tick's common signed turn with its departure site's probability or stays. Wrap modulo "
        "the ring size. All moves are simultaneous. Free means no two markers ever share a site "
        "after a tick. Report log_free (natural log of its probability). All remaining outputs "
        "condition on free. Pair the final occupied sites in increasing numeric order, first with "
        "second, third with fourth and so on. The score is discount raised to the sum of within-pair "
        "differences (higher minus lower). Report span (mean score), odd (probability an odd number "
        "occupy band just after floor(ticks/2) ticks) and winding (probability total net seam "
        "crossings over all markers is 1 modulo 3, counting last to 0 as +1 and reverse as -1). "
        "joint is the mean of the score set to zero unless BOTH events occur. short contains "
        "checks [starts,turns,outputs] on the same ring and discount, rounded to 11 decimals.",
        data, values, {k: 1e-5 for k in values}, recovered,
        _forecast([data["mean"]] * n, starts, turns, [], discount),
        train, _features(starts, turns), ["Synthetic ring exclusion inspired by PolFidelityBench pol_x18."],
    )


def cases(seed: int) -> list[Case]:
    rng = random.Random(f"{seed}:pol_b1")
    for _ in range(64):
        try:
            case = _draw(rng)
        except ValueError:
            continue
        if all(abs(x - case.recovered[k]) < 1e-7 for k, x in case.values.items()):
            return [case]
    raise ValueError("Unresolved anonymous checkpoint panel")
