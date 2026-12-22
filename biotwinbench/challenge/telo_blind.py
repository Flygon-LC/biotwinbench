"""Selection-biased observations of a synthetic telomere genealogy.

A node is either a tip index or (left, right, joint daughter increments).
All three possible ancestral increments and all nine daughter pairs have
positive mass. The public solver uses neither the generator's tree shape
nor its choice of distributions.
"""

from functools import lru_cache
from math import comb, fsum
from random import Random

from . import Case


class _Ambiguous(ValueError):
    pass


def _normalize(values):
    total = fsum(values)
    return tuple(v/total for v in values)


def _genealogy(rng, tips):
    if len(tips) == 1:
        return tips[0]
    lower = max(1, len(tips)//3)
    cut = rng.randint(lower, len(tips) - lower)
    a = _genealogy(rng, tips[:cut])
    b = _genealogy(rng, tips[cut:])
    return a, b, _normalize([rng.randint(1, 24) for _ in range(9)])


def _observe(tree, root, rates):
    # Independence across vertices survives selection on no reports.
    # A unit passed to a clade must escape each of its descendants.
    means = [0.] * len(rates)

    def visit(node):
        if isinstance(node, int):
            return [node], 1-rates[node], 1.
        a, b, joint = node
        left, x, p = visit(a)
        right, y, q = visit(b)
        weights = [v * x**(k//3) * y**(k%3) for k, v in enumerate(joint)]
        mass = fsum(weights)
        for group, offset in ((left, [k//3 for k in range(9)]), (right, [k%3 for k in range(9)])):
            effect = fsum(w*j for w, j in zip(weights, offset))/mass
            for i in group:
                means[i] += effect
        return left+right, x*y, p*q*mass

    _, escape, z = visit(tree)
    keep = z * fsum(p*escape**j for j, p in enumerate(root))
    center = fsum(means)/len(means)
    return [rates, keep, [m-center for m in means]]


def _sisters(left, right):
    # Let x,y be the two clade escape probabilities. Sister differences
    # cancel every common ancestor, including the unknown centering. The
    # remaining tilt is the difference of two logarithmic derivatives of
    # the sibling PGF. Clear the denominator and fix the constant term to
    # one. The eight other coefficients are unconstrained in this fit.
    x, u = left
    y, v = right
    matrix = []
    for a, b, m, n in zip(x, y, u, v):
        d = m-n
        ab, aa, bb = a*b, a*a, b*b
        matrix.append([(d+1)*b, (d+2)*bb, (d-1)*a, d*ab, (d+1)*ab*b,
                       (d-2)*aa, (d-1)*aa*b, d*aa*bb, -d])
    for k in range(8):
        pivot = max(range(k, len(matrix)), key=lambda i: abs(matrix[i][k]))
        matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
        row = matrix[k]
        if abs(row[k]) < 1e-10:
            raise _Ambiguous("Rank-deficient clade comparison")
        for i in range(k+1, len(matrix)):
            target = matrix[i]
            scale = target[k]/row[k]
            for j in range(k+1, 9):
                target[j] -= scale*row[j]
    if any(abs(row[8]) > 1e-7 for row in matrix[8:]):
        return None
    solution = [0.] * 8
    for k in reversed(range(8)):
        row = matrix[k]
        solution[k] = (row[8] - fsum(row[j]*solution[j] for j in range(k+1, 8)))/row[k]
    if min(solution) <= 0:
        return None
    return _normalize([1, *solution])


def _collapse(left, right, law):
    x, u = left
    y, v = right
    means, likelihood = [], []
    for a, b, m, n in zip(x, y, u, v):
        w = [p*s*t for p, (s, t) in zip(law, ((s, t) for s in (1, a, a*a) for t in (1, b, b*b)))]
        z = fsum(w)
        likelihood.append(z)
        adjustment = fsum((i//3+i%3)*q for i, q in enumerate(w))/z
        means.append((m+n-adjustment)/2)
    return ([a*b for a, b in zip(x, y)], means), likelihood


def _recover(data):
    rows = data["batches"]
    n = len(rows[0][0])
    clades = {(1 << i): ([1-r[i] for r, _, _ in rows], [y[i] for _, _, y in rows]) for i in range(n)}
    active = {(1 << i): i for i in range(n)}
    tested = {}
    remaining = [p for _, p, _ in rows]

    def compare(a, b):
        if (a, b) not in tested:
            tested[a, b] = _sisters(clades[a], clades[b])
        return tested[a, b]

    while len(active) > 1:
        found = False
        for a in sorted(active):
            for b in sorted(active):
                if a >= b:
                    continue
                law = compare(a, b)
                if law is not None:
                    active[a | b] = active.pop(a), active.pop(b), law
                    clades[a | b], factors = _collapse(clades[a], clades[b], law)
                    remaining = [p/z for p, z in zip(remaining, factors)]
                    found = True
                    break
            if found:
                break
        if not found:
            raise _Ambiguous("No compatible sister pair")

    # Check all incomparable clades, even those that never coexisted during
    # this contraction order. Any competing tree has to start with a cherry.
    # This certificate forces every possible first contraction and then,
    # inductively, every subsequent one, up to child permutations.
    for a in clades:
        for b in clades:
            if a < b and not a & b and (a | b) not in clades and compare(a, b) is not None:
                raise _Ambiguous("Spurious compatible pair")
    tree = next(iter(active.values()))
    escape, _ = clades[(1 << n)-1]
    i = min(range(len(rows)), key=escape.__getitem__)
    j = max(range(len(rows)), key=escape.__getitem__)
    x, y = escape[i], escape[j]
    if y-x < .01 or y > .9999:
        raise _Ambiguous("Root support unresolved")
    # The residual retention curve is quadratic and equals one at unity.
    dx = (1-remaining[i])/(1-x)
    dy = (1-remaining[j])/(1-y)
    two = (dy-dx)/(y-x)
    one = dx-two*(1+x)
    root = (1-one-two, one, two)
    if min(root) <= 0 or any(abs(a-(root[0]+one*x+two*x*x)) > 1e-7 for a, x in zip(remaining, escape)):
        raise _Ambiguous("Inconsistent root law")
    return tree, root


def _private(tree, root, rates, cuts):
    """Direct conditional tree DP, counting reports from whole tip burdens."""
    @lru_cache(maxsize=None)
    def visit(node, before, after):
        if isinstance(node, int):
            p = rates[node]
            d = before*(int(node == len(rates)-1)-int(node == 0))
            a, b = before >= cuts[node], after >= cuts[node]
            rows = []
            for h in range(3):
                w = comb(before, h) * p**h * (1-p)**max(0, before-h)
                rows.append([w, w*d, w*a, w*b, w*(not a), w*(not b), w*(not (a or b))])
            return rows
        left, right, law = node
        out = [[0.]*7 for _ in range(3)]
        for k, p in enumerate(law):
            i, j = divmod(k, 3)
            a = visit(left, before+i, after+j)
            b = visit(right, before+j, after+i)
            for h in range(3):
                for n in range(h+1):
                    x, y, z = a[n], b[h-n], out[h]
                    z[0] += p*x[0]*y[0]
                    for u in (1, 2, 3):
                        z[u] += p*(x[u]*y[0]+x[0]*y[u])
                    for u in (4, 5, 6):
                        z[u] += p*x[u]*y[u]
        return out

    by_root = [[p*v for v in visit(tree, i, i)[2]] for i, p in enumerate(root)]
    visit.cache_clear()
    z, contrast, pre, post, safe, intact, both = map(fsum, zip(*by_root))
    return dict(selected=z, contrast=contrast/z, founder_two=by_root[2][0]/z,
                affected=pre/z, reassigned=post/z, clear=safe/z,
                acquired=(safe-both)/z, escaped=(intact-both)/z)


def _times(x, y):
    return x[0]*y[0], x[0]*y[1]+x[1]*y[0], x[0]*y[2]+x[1]*y[1]+x[2]*y[0]


def _plus(x, y):
    return x[0]+y[0], x[1]+y[1], x[2]+y[2]


def _replay(tree, root, rates, cuts):
    """Alternative DP. Attach report counts at the *origin* of each burden unit.

    Any unit added to an incoming clade has its own independent report trials
    across the descendant tips. Their count polynomial can be truncated after
    degree two because higher-order events cannot contribute to the query.
    """
    zero, unit = (0., 0., 0.), (1., 0., 0.)

    def subtree(node):
        if isinstance(node, int):
            def leaf(x, y):
                prior, post = x < cuts[node], y < cuts[node]
                diff = x*(int(node == len(rates)-1)-int(node == 0))
                return (unit, (diff, 0., 0.), unit if not prior else zero, unit if not post else zero,
                        unit if prior else zero, unit if post else zero, unit if prior and post else zero)
            return (1-rates[node], rates[node], 0.), leaf

        a, b, law = node
        x, left = subtree(a)
        y, right = subtree(b)
        weights = []
        for k, p in enumerate(law):
            i, j = divmod(k, 3)
            w = _times((unit, x, _times(x, x))[i], (unit, y, _times(y, y))[j])
            weights.append((i, j, tuple(p*v for v in w)))

        @lru_cache(maxsize=None)
        def join(u, v):
            out = [zero]*7
            for i, j, w in weights:
                l, r = left(u+i, v+j), right(u+j, v+i)
                for k in (0, 4, 5, 6):
                    out[k] = _plus(out[k], _times(w, _times(l[k], r[k])))
                a0, b0 = _times(w, l[0]), _times(w, r[0])
                for k in (1, 2, 3):
                    out[k] = _plus(out[k], _plus(_times(b0, l[k]), _times(a0, r[k])))
            return out

        return _times(x, y), join

    x, at_root = subtree(tree)
    mix = [[p*_times(factor, col)[2] for col in at_root(i, i)]
           for i, (factor, p) in enumerate(zip((unit, x, _times(x, x)), root))]
    z = fsum(t[0] for t in mix)
    _, delta, n, m, pre, post, joint = [fsum(row)/z for row in zip(*mix)]
    return dict(selected=z, contrast=delta, founder_two=mix[2][0]/z, affected=n, reassigned=m,
                clear=pre, acquired=pre-joint, escaped=post-joint)


def solve(data):
    return _replay(*_recover(data), data["query"], data["cuts"])


def _case(rng):
    labels = list(range(15))
    rng.shuffle(labels)
    tree = _genealogy(rng, labels)
    root = _normalize([rng.randint(1, 24) for _ in range(3)])
    data = {
        "batches": [_observe(tree, root, [rng.uniform(.002, scale) for _ in labels])
                    for scale in [.15, .22, .4, .55, .8]*4],
        "query": [rng.uniform(.01, .12) for _ in labels],
        "cuts": [rng.randint(6, 9) for _ in labels],
    }
    rng.shuffle(data["batches"])
    values = _private(tree, root, data["query"], data["cuts"])
    if min(values["acquired"], values["escaped"]) < .0005:
        raise _Ambiguous("Degenerate transfer")
    recovered = solve(data)

    def features(p, hits):
        return [hits, fsum(p), fsum(v*v for v in p), p[0], p[-1], max(p)]

    # A pooled model preserving the first moment but ignoring the
    # assignment of individual shocks predicts no change in tail status.
    shortcut = dict(reassigned=values["affected"], acquired=0, escaped=0)
    return Case(
        "telo_b1", "L3_cellular_fate_ecm",
        "Recover a synthetic telomere genealogy. A fixed unknown rooted full binary tree "
        "has one tip per array position. The founder starts with a random integer burden "
        "in 0..2. At every fork each daughter inherits the parent burden and adds 0, 1 or 2. "
        "Each fork has its own arbitrary joint distribution for the two increments. All nine "
        "pairs and all three founder values have positive probability. Draws at distinct forks "
        "and the founder draw are mutually independent. Same laws across batches. "
        "A tip reports each unit of its final burden independently with the given tip probability, "
        "independently across tips even for inherited units. Each batch row gives [probabilities, "
        "fraction with zero reports anywhere, centered mean tip burdens in that zero-report "
        "subset]. Centering subtracts the arithmetic mean over tips. These are population "
        "readings at floating point precision. For query probabilities report selected, the "
        "probability of exactly TWO reports total. All remaining outputs condition on that "
        "event. Report contrast (expected last tip burden minus first), founder_two (chance "
        "founder burden equals 2), affected (expected number of tips at or above their own "
        "cuts), and clear (probability none reach their cuts). Keeping the selected draws, "
        "exchange the two realized increments at every fork simultaneously and recompute "
        "burdens from the founder. Keep tip labels, cuts and selection fixed. Report reassigned "
        "(expected affected count after exchange), acquired (probability clear before but "
        "not after) and escaped (probability clear after but not before).",
        data, values, {k: 1e-6 for k in values}, recovered, shortcut,
        [(features(p, 0), {"selected": z, "contrast": y[-1]-y[0]}) for p, z, y in data["batches"]],
        features(data["query"], 2), ["Synthetic extension of OntogenyBench ont_05 and TeloBench telo_x19."],
    )


def cases(seed: int) -> list[Case]:
    rng = Random(f"telo_b1:{seed}")
    for _ in range(24):
        try:
            case = _case(rng)
        except _Ambiguous:
            continue
        if all(abs(case.recovered[k]-v) < case.tolerances[k]/100 for k, v in case.values.items()):
            return [case]
    raise ValueError("No identifiable genealogy")
