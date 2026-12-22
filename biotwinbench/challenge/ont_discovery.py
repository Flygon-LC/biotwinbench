"""Two synthetic mechanism-discovery panels with independently identifiable readouts.

The hidden tree states are never needed by the inverse. Context log odds are
linear functionals of the state (including ascertainment constants because
the state sums to one). A full-rank set of these functionals and a fully
crossed set of subtrees suffice to identify both composition laws in a new
basis. The spatial inverse instead separates two unlabelled cohorts by
marker moments and uses triple correlations to recover an oriented response
up to rotation. The maximum-at-source constraint fixes that last ambiguity.
"""

from __future__ import annotations

import cmath
import math
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from random import Random

from . import Case


def _dot(x, y):
    return math.fsum(i * j for i, j in zip(x, y, strict=True))


def _normalize(x):
    s = math.fsum(x)
    return [a / s for a in x]


_TREE_PROMPT = (
    "Synthetic lineage reconstruction. Parse strings in prefix order. J and K each join two "
    "ordered subtrees. Letters a,b,c are leaves. Every node carries an unobserved distribution "
    "over at most five common states. A leaf letter always has the same distribution. For a "
    "join, independently draw one state from each child's distribution, then draw a parent "
    "state from a fixed categorical law indexed by join symbol and ordered pair of states. "
    "Pass the full resulting distribution upward. Root categories E,L,R have log odds E/R and "
    "L/R that are unknown fixed affine functions of the final distribution. In rows "
    "[tree,E,L], the probabilities are AFTER sampling in proportion to the three capture "
    "weights in E,L,R order. Rows are population readings rounded to 14 decimals. "
    "Predict the two query trees BEFORE capture. Digit i stands for the same letter at all "
    "occurrences in both trees. Founder i independently gives a with probability prior[i] or "
    "b otherwise, then condition the five choices on exactly two a founders. Literal letters "
    "are unaffected. The two root category draws are independent conditional on these choices. "
    "Report marginal E and L probabilities in each arm (first_e,first_l,second_e,second_l), "
    "their joint probability of first E and second L (joint), covariance of those two event "
    "indicators (covariance), and probability of second R given first E (conditional_r). "
    "For captured_l report P(second L | first E) if a pair enters an archive with relative "
    "weight capture[first category] times capture[second category]. Explain why the observed "
    "proportions can determine predictions even when the hidden state labels are unknown."
)


def _parse(s):
    def read(i):
        if s[i] not in "JK":
            return s[i], i + 1
        left, j = read(i + 1)
        right, k = read(j)
        return (s[i], left, right), k

    tree, consumed = read(0)
    if consumed != len(s):
        raise ValueError("trailing tree symbols")
    return tree


def _forward_tree(rng):
    """Generate categorical transitions and two latent-state readout contrasts."""
    def draw(peak):
        v = [rng.uniform(.005, .07) for _ in range(5)]
        v[peak] += 1
        return _normalize(v)

    seen = {}
    leaves = {s: draw(i) for i, s in enumerate("abc")}
    peaks = {("J", 0, 1): 3, ("K", 1, 2): 4}
    for symbol, i, j in product("JK", range(5), range(5)):
        key = (symbol, i, j)
        seen[key] = draw(peaks.get(key, rng.randrange(5)))
    detectors = [[rng.uniform(-1.6, 1.6) for _ in range(5)] for _ in range(2)]

    @lru_cache(None)
    def state(tree):
        if isinstance(tree, str):
            return leaves[tree]
        symbol, left, right = tree
        z = [0.] * 5
        for i, a in enumerate(state(left)):
            for j, b in enumerate(state(right)):
                for k, p in enumerate(seen[symbol, i, j]):
                    z[k] += a * b * p
        return z

    def observe(tree):
        return _normalize([math.exp(_dot(w, state(tree))) for w in detectors] + [1.])

    return observe


def _tree_data(rng, observe):
    anchors = ["a", "b", "c", "Jab", "Kbc"]
    nodes = anchors + [s + a + b for s, a, b in product("JK", anchors, anchors)]
    trees = {context.replace("_", t) for t in nodes for context in ("_", "Ja_", "K_c")}
    capture = rng.sample(range(2, 10), 3)
    rows = []
    for t in sorted(trees):
        observed = _normalize([p * w for p, w in zip(observe(_parse(t)), capture)])
        rows.append([t, round(observed[0], 14), round(observed[1], 14)])
    rng.shuffle(rows)

    def query_tree():
        forest = list("0123401234ac")
        rng.shuffle(forest)
        while len(forest) > 1:
            i = rng.randrange(len(forest) - 1)
            forest[i:i + 2] = [rng.choice("JK") + forest[i] + forest[i+1]]
        return forest[0]

    return dict(rows=rows, capture=capture, prior=[v / 100 for v in rng.sample(range(18, 84), 5)],
                query=[query_tree(), query_tree()])


def _tree_gold(observe, data):
    # Condition on each pair of active founders and form the entire categorical table.
    table = [[0.] * 3 for _ in range(3)]
    for pair in combinations(range(5), 2):
        weight = math.prod(v if i in pair else 1-v for i, v in enumerate(data["prior"]))
        letters = {ord(str(i)): "a" if i in pair else "b" for i in range(5)}
        a, b = [observe(_parse(t.translate(letters))) for t in data["query"]]
        for i, j in product(range(3), repeat=2):
            table[i][j] += weight * a[i] * b[j]
    z = sum(map(sum, table))
    first_e = sum(table[0]) / z
    second_l = sum(t[1] for t in table) / z
    return dict(first_e=first_e, first_l=sum(table[1]) / z, second_e=sum(t[0] for t in table) / z,
                second_l=second_l, joint=table[0][1] / z, covariance=table[0][1] / z - first_e * second_l,
                conditional_r=table[0][2] / sum(table[0]),
                captured_l=table[0][1] * data["capture"][1] / _dot(table[0], data["capture"]))


def _contexts(tree):
    """All (subtree, one-hole context) factorizations of an observed string."""
    for i in range(len(tree)):
        pending, j = 1, i
        while pending:
            pending += 1 if tree[j] in "JK" else -1
            j += 1
        yield tree[i:j], tree[:i] + "_" + tree[j:]


def _inverse(matrix):
    n = len(matrix)
    aug = [row + [float(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(aug[j][i]))
        aug[i], aug[pivot] = aug[pivot], aug[i]
        if abs(aug[i][i]) < 1e-10:
            raise ValueError("rank-deficient panel")
        aug[i] = [x / aug[i][i] for x in aug[i]]
        for j in range(n):
            if j != i:
                aug[j] = [x - aug[j][i] * y for x, y in zip(aug[j], aug[i])]
    return [row[n:] for row in aug]


def _tree_inverse(data):
    # Discover complete contexts and a closed training block from the public tree labels.
    odds = {}
    support = defaultdict(set)
    for tree, e, late in data["rows"]:
        r = 1 - e - late
        odds[tree] = [math.log(e / r), math.log(late / r)]
        for t, ctx in _contexts(tree):
            support[ctx].add(t)
    contexts = sorted(ctx for ctx in support if len(support[ctx]) > 5)
    span = set.intersection(*(support[c] for c in contexts))
    base = sorted(t for t in span if all(s + t + t in span for s in "JK"))
    if len(base) != 5 or any(s + a + b not in span for s, a, b in product("JK", base, base)):
        raise ValueError("incomplete tree panel")

    def features(t):
        return [1.] + [x for ctx in contexts for x in odds[ctx.replace("_", t)]]

    # Pivot the redundant detector rows, keeping an explicit affine coordinate.
    rows = list(zip(*(features(t) for t in base)))
    residual = [list(r) for r in rows]
    selected = []
    for step in range(len(base)):
        idx = max(range(len(rows)), key=lambda j: _dot(residual[j], residual[j])) if step else 0
        selected.append(idx)
        v = residual[idx]
        mag = _dot(v, v)
        if mag < 1e-8:
            raise ValueError("poorly conditioned tree readout")
        for j, row in enumerate(residual):
            ratio = _dot(row, v) / mag
            residual[j] = [x - ratio * y for x, y in zip(row, v)]
    inv = _inverse([list(rows[i]) for i in selected])

    def project(t):
        f = features(t)
        obs = [f[i] for i in selected]
        return [_dot(row, obs) for row in inv]

    tensors = {s: [[project(s + a + b) for b in base] for a in base] for s in "JK"}
    readout = list(zip(*(odds[t] for t in base)))
    weights = data["capture"]

    @lru_cache(None)
    def apply(tree):
        if isinstance(tree, str):
            return project(tree)
        s, a, b = tree
        left, right = apply(a), apply(b)
        scaled = [[_dot(rows, right) for rows in zip(*row)] for row in tensors[s]]
        return [_dot(col, left) for col in zip(*scaled)]

    def predict(t):
        z = apply(_parse(t))
        ratios = [math.exp(_dot(v, z)) for v in readout] + [1.]
        return _normalize([a / b for a, b in zip(ratios, weights)])

    return predict


def recover_tree(data):
    predict = _tree_inverse(data)
    # The common all-inactive probability cancels under the count restriction.
    pairs = []
    for assignment in product("ab", repeat=len(data["prior"])):
        if assignment.count("a") != 2:
            continue
        w = math.prod(p / (1-p) for s, p in zip(assignment, data["prior"]) if s == "a")
        first, second = [predict("".join(assignment[int(c)] if c.isdigit() else c for c in t))
                         for t in data["query"]]
        pairs.append((w, first, second))
    total = sum(w for w, _, _ in pairs)

    def mean(f):
        return sum(w * f(u, v) for w, u, v in pairs) / total

    e, late = mean(lambda a, b: a[0]), mean(lambda a, b: b[1])
    joint = mean(lambda a, b: a[0] * b[1])
    return dict(first_e=e, first_l=mean(lambda a, b: a[1]), second_e=mean(lambda a, b: b[0]),
                second_l=late, joint=joint, covariance=joint-e*late,
                conditional_r=mean(lambda a, b: a[0] * b[2]) / e,
                captured_l=joint * data["capture"][1] / mean(lambda a, b: a[0] * _dot(b, data["capture"])))


def _tree_case(rng):
    for _ in range(100):
        observe = _forward_tree(rng)
        panel = _tree_data(rng, observe)
        gold = _tree_gold(observe, panel)
        # Exclude cases where breaking the coupling is numerically invisible.
        if abs(gold["covariance"]) < 2e-5:
            continue
        try:
            recovered = recover_tree(panel)
        except ValueError as exc:
            if "poorly conditioned" not in str(exc):
                raise
            continue
        break
    else:
        raise ValueError("could not resolve shared founder signal")

    def features(t):
        return [t.count("J"), t.count("K"), int(t.startswith("J")), *(t.count(k) for k in "abc")]

    def deweight(e, late):
        a, b, _ = _normalize([v / w for v, w in zip([e, late, 1-e-late], panel["capture"])])
        return dict(first_e=a, first_l=b)

    query = features(panel["query"][0])
    query[3] += 4   # two selected founders, each appearing twice
    query[4] += 6
    return Case("ont_d1", "L3_cellular_fate_ecm", _TREE_PROMPT, panel, gold,
                dict.fromkeys(gold, 2e-6), recovered,
                dict(joint=gold["first_e"] * gold["second_l"], covariance=0.),
                [(features(t), deweight(e, late)) for t, e, late in panel["rows"]], query,
                ["Synthetic inverse model inspired by OntogenyBench ont_05, ont_11 and ont_18."])


_FIELD_PROMPT = (
    "Synthetic patterning on a ring with sites numbered from zero in list order. Each "
    "individual belongs to persistent class U or V. Two cohorts have different unknown class "
    "mixtures. Within each class a pair of independent binary markers uses the "
    "same probability of being positive across cohorts, lower in U than V. marker and both are the probability of a "
    "specified marker and the probability both are positive, respectively. "
    "Each class has its own two arbitrary real linear transfers A and B on the ring, "
    "nonnegative on nonnegative input and commuting with every rotation. A single-site "
    "unit input gives A's unique maximum at that site. Under calibration the input site "
    "is independently uniform, even conditional on class and marker outcomes. For the SAME "
    "input and individual record the raw alternative responses a from A and b from B. "
    "Each cohort reports population moments, with cross[i] the mean of a[0] times b[i], "
    "and triple[i][j] the mean of a[0] times a[i] times a[j]. Indices may coincide. "
    "Calibration and check measurements are rounded to 14 decimals. "
    "For checks and the query, select the indicated zero-based cohort conditional on exactly "
    "one positive marker. Use the supplied input at its stated orientation. Apply word from "
    "left to right. After EACH transfer, including the last, divide each site value by one "
    "plus that site's current value. Do this separately per individual. Report population "
    "means of final sum (total), final sum weighted by zero-based site (moment), response "
    "at site 0 (origin), and sum of squared site values (energy). Also report U fraction "
    "before and after marker selection (u_before, u_after), each class's marker probability "
    "(marker_u, marker_v), selected mean site 0 value for the reversed word (reversed_origin) "
    "and covariance between site 0 responses in the two word orders for the SAME selected "
    "individual. Explain how the population observations support a prediction with a fixed "
    "input orientation."
)


def _field_data(rng):
    n = 17

    def shape():
        # The source is uniquely dominant, avoiding vanishing Fourier coefficients.
        s = [rng.uniform(.001, .029) for _ in range(n)]
        s[0] = rng.uniform(.59, .78)
        for i in rng.sample(range(1, n), 2):
            s[i] += rng.uniform(.07, .19)
        return s

    transfer = []
    for _ in range(2):
        a, b = shape(), shape()
        off = rng.randrange(1, n)
        transfer.append({"A": a, "B": b[off:] + b[:off]})
    marker = [rng.uniform(.12, .32), rng.uniform(.58, .86)]
    weights = [rng.uniform(.61, .87), rng.uniform(.13, .4)]
    panels = []
    for w in weights:
        terms = [(z / n, tr["A"], tr["B"]) for z, tr in zip((w, 1-w), transfer)]
        panels.append({
            "marker": round(_dot([w, 1-w], marker), 14),
            "both": round(_dot([w, 1-w], [v*v for v in marker]), 14),
            "cross": [round(math.fsum(p * a[k] * b[(k+i) % n] for p, a, b in terms for k in range(n)), 14)
                      for i in range(n)],
            "triple": [[round(math.fsum(p * a[k] * a[(k+i) % n] * a[(k+j) % n]
                                  for p, a, b in terms for k in range(n)), 14)
                        for j in range(n)] for i in range(n)],
        })

    def design(word):
        pulse = [0.] * n
        for i in rng.sample(range(n), 5):
            pulse[i] = rng.randint(15, 130) / 100
        return {"cohort": rng.randrange(2), "input": pulse, "word": word}

    checks = [design(w) for w in ("A", "B", "AB", "AA", "BA", "BB", "BAA")]
    query = design(rng.choice(["ABBABA", "BAAABB", "AABBAB", "BBAABA"]))
    for check in checks:
        y = _field_gold(transfer, marker, weights, check)
        check.update({k: round(y[k], 14) for k in ("total", "moment")})
    return {"cohorts": panels, "checks": checks, "query": query}, transfer, marker, weights


def _field_gold(transfer, marker, weights, query):
    def repeat(tr, word):
        x = query["input"]
        n = len(x)
        for letter in word:
            amps = tr[letter]
            y = [math.fsum(v * amps[(j-i) % n] for i, v in enumerate(x)) for j in range(n)]
            x = [v / (1+v) for v in y]
        return x

    w = weights[query["cohort"]]
    strata = _normalize([m * 2 * p * (1-p) for m, p in zip((w, 1-w), marker)])
    forward = [repeat(tr, query["word"]) for tr in transfer]
    rev = [repeat(tr, query["word"][::-1])[0] for tr in transfer]
    population = [_dot(strata, sites) for sites in zip(*forward)]
    r0 = _dot(strata, rev)
    return dict(total=math.fsum(population), moment=math.fsum(i * v for i, v in enumerate(population)),
                origin=population[0], energy=_dot(strata, [_dot(z, z) for z in forward]),
                u_before=w, u_after=strata[0], marker_u=marker[0], marker_v=marker[1],
                reversed_origin=r0, covariance=_dot(strata, [x[0] * v for x, v in zip(forward, rev)])
                - population[0] * r0)


@lru_cache(maxsize=8)
def _waves(n):
    return [[cmath.exp(-2j * math.pi * k * t / n) for t in range(n)] for k in range(n)]


def _fourier(x):
    return [sum(i*j for i, j in zip(x, row)) for row in _waves(len(x))]


def _spatial(x):
    return [z.real / len(x) for z in _fourier([v.conjugate() for v in x])]


def _transfer_fit(triple, cross):
    """Recover an oriented pair from one class's bispectrum and cross spectrum."""
    n = len(cross)
    zero = _fourier([sum(row) for row in triple])
    adjacent = _fourier([sum(i*j for i, j in zip(row, _waves(n)[1])) for row in triple])
    dc = (n * zero[0].real) ** (1 / 3)
    powers = [n * v.real / dc for v in zero]
    if min(powers) < .001:
        raise ValueError("insufficiently resolved spatial frequencies")
    angles = [0.]
    for z in adjacent:
        angles.append(angles[-1] - cmath.phase(z))
    # Closing this phase path leaves an integral rotation undetermined.
    a = [cmath.rect(math.sqrt(v), angles[k] - k * angles[n] / n) for k, v in enumerate(powers)]
    spatial = _spatial(a)
    peak = spatial.index(max(spatial))
    a = _fourier(spatial[peak:] + spatial[:peak])
    b = [n * z / u.conjugate() for z, u in zip(_fourier(cross), a)]
    return {"A": a, "B": b}


def _field_inverse(data):
    left, right = data["cohorts"]
    slope = (left["both"] - right["both"]) / (left["marker"] - right["marker"])
    intercept = left["both"] - slope * left["marker"]
    spread = math.sqrt(slope**2 + 4 * intercept)
    u, v = (slope - spread) / 2, (slope + spread) / 2
    weights = [(v - panel["marker"]) / spread for panel in data["cohorts"]]
    inv = _inverse([[w, 1-w] for w in weights])
    fits = []
    for mix in inv:
        cross = [_dot(mix, values) for values in zip(left["cross"], right["cross"])]
        triple = [[_dot(mix, cell) for cell in zip(*pair)]
                  for pair in zip(left["triple"], right["triple"])]
        fits.append(_transfer_fit(triple, cross))
    return u, v, weights, fits


def recover_field(data):
    u, v, weights, fits = _field_inverse(data)
    query = data["query"]
    w = weights[query["cohort"]]
    posterior = 1 / (1 + (1-w) * v * (1-v) / (w * u * (1-u)))

    def run(tr, word):
        x = query["input"]
        for s in word:
            y = _spatial([i * j for i, j in zip(_fourier(x), tr[s])])
            x = [1 - 1 / (1 + z) for z in y]
        return x

    def average(items):
        a, b = items
        return b + posterior * (a-b)

    front = [run(tr, query["word"]) for tr in fits]
    back = [run(tr, reversed(query["word"]))[0] for tr in fits]
    pooled = list(map(average, zip(*front)))
    return dict(total=sum(pooled), moment=_dot(pooled, range(len(pooled))), origin=pooled[0],
                energy=average(_dot(x, x) for x in front), u_before=w, u_after=posterior,
                marker_u=u, marker_v=v, reversed_origin=average(back),
                covariance=posterior * (1-posterior) * (front[0][0]-front[1][0]) * (back[0]-back[1]))


def _field_case(rng):
    for _ in range(50):
        data, transfer, marker, weights = _field_data(rng)
        values = _field_gold(transfer, marker, weights, data["query"])
        if abs(values["origin"] - values["reversed_origin"]) < .0005 or abs(values["covariance"]) < 2e-5:
            continue
        try:
            inferred = recover_field(data)
        except ValueError as exc:
            if "insufficiently resolved" not in str(exc):
                raise
            continue
        break
    else:
        raise ValueError("insufficient directional contrast")

    def features(row):
        x, word = row["input"], row["word"]
        return [row["cohort"], sum(x), _dot(x, range(len(x))), word.count("A"),
                word.count("B"), int(word[0] == "A"), word.count("AB")]

    train = [(features(q), {"total": q["total"], "moment": q["moment"]}) for q in data["checks"]]
    return Case("ont_d2", "L3_cellular_fate_ecm", _FIELD_PROMPT, data, values,
                dict.fromkeys(values, 2e-6), inferred,
                dict(reversed_origin=values["origin"]), train, features(data["query"]),
                ["Synthetic spatial inverse inspired by OntogenyBench ont_13 and ont_14."])


def cases(seed: int) -> list[Case]:
    panel = [_tree_case(Random(f"ont_d1:{seed}")), _field_case(Random(f"ont_d2:{seed}"))]
    for case in panel:
        if not all(abs(case.recovered[k]-v) <= case.tolerances[k] for k, v in case.values.items()):
            raise ValueError(f"{case.id}: unstable discovery reconstruction")
    return panel
