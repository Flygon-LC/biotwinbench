"""Partition sums of closed histories under four different sampling laws."""

from functools import lru_cache
from math import comb, factorial, fsum, log
from random import Random

from . import Case
from .multiplex import LETTERS, PROMPT, add, eye, generate, mul, recover, trace


def _loops(m, n, cap):
    """Nested, type-matched proofreading excursions. A stall consumes one step."""
    empty = eye(len(m["A"]))

    @lru_cache(None)
    def pair(size, depth):
        interior = walk(size, depth)
        return add(mul(mul(m["A"], interior), m["B"]), mul(mul(m["C"], interior), m["D"]))

    @lru_cache(None)
    def walk(size, depth):
        if size == 0:
            return empty
        if depth > size//2:
            return walk(size, size//2)
        total = mul(m["E"], walk(size-1, depth))
        if depth:
            for r in range(size-1):
                outer = pair(r, min(depth-1, r//2))
                total = add(total, mul(outer, walk(size-2-r, depth)))
        return total

    return trace(walk(n, cap))


def _ends(m, n, limit):
    """Wrap pairs around the previous history. Track EE count and the exposed DD flags."""
    empty = eye(len(m["A"]))
    states = {(0, False, False): empty}
    for t in range(n):
        following = {}
        for (hits, first, last), inside in states.items():
            for a, b in ("AB", "BA", "CC", "DD", "EE"):
                is_d = a == "D"
                count = hits + (a == "E") if limit < n else 0
                if (last and is_d) or count > limit:
                    continue
                key = count, first if t else is_d, is_d
                value = mul(mul(m[a], inside), m[b])
                following[key] = add(following[key], value) if key in following else value
        states = following
    return fsum(trace(w) for (_, first, last), w in states.items() if not (first and last))


def _tree(m, n, cap):
    """Sum preorder histories of full plane binary trees with n leaves."""
    leaf = add(m["D"], m["E"])

    @lru_cache(None)
    def tree(size, height):
        if size == 1:
            return leaf
        if height > size-1:
            return tree(size, size-1)
        if size > 2**height:
            return None
        result = None
        for left in range(1, size):
            right = size-left
            x, y = tree(left, height-1), tree(right, height-1)
            if x is not None and y is not None:
                a = "A" if left < right else "B" if left == right else "C"
                term = mul(m[a], mul(x, y))
                result = term if result is None else add(result, term)
        return result

    val = tree(n, cap)
    return trace(val) if val else 0.


def _cycles(m, n, cap):
    """Condition on the labelled cycle containing the smallest remaining label."""
    # Cues A,B,C on a cycle must avoid equal neighbours including the seam.
    # A 3-by-3 block power enumerates rooted cue strings with that boundary.
    total = [1.]
    for start in range(3):
        prev = [None]*3
        prev[start] = m["ABC"[start]]
        for size in range(2, min(cap, n)+1):
            nxt = []
            for j, a in enumerate("ABC"):
                entries = [v for i, v in enumerate(prev) if v and i != j]
                acc = add(*entries) if len(entries) == 2 else entries[0] if entries else None
                nxt.append(mul(acc, m[a]) if acc else None)
            prev = nxt
            if start == 0:
                total.append(0.)
            total[size-1] += fsum(trace(v) for j, v in enumerate(prev) if v and j != start)
    z = [1., 0.]
    for size in range(2, n+1):
        z.append(fsum(comb(size-1, length-1)*factorial(length-1)*total[length-1] * z[size-length]
                      for length in range(2, min(size, cap)+1)))
    return z[n]


def _forecast(tid, m, n, cap):
    if tid == "pol_m1":
        full, clipped = _loops(m, n, n//2), _loops(m, n, cap)
    elif tid == "telo_m1":
        full, clipped = _ends(m, n, n), _ends(m, n, cap)
    elif tid == "ont_m1":
        full, clipped = _tree(m, n, n-1), _tree(m, n, cap)
    else:
        full, clipped = _cycles(m, n, n), _cycles(m, n, cap)
    return log(full), 1-clipped/full


# id: state dimension, populations, length, threshold, calibration lengths, question
TASKS = {
    "pol_m1": (6, 2, 24, 4, [4, 5, 6, 7, 8, 9],
               "Proofreading excursions. Sum over length n strings read from an empty stack. "
               "A and C push their own letter. B pops A only and D pops C only. E leaves the "
               "stack unchanged. Forbid unmatched pops and require an empty final stack. "
               "The event is that stack depth ever strictly exceeds cap."),
    "telo_m1": (5, 3, 46, 6, [3, 4, 5, 6, 7, 8],
                "Paired telomere ends. Assign n ordered pairs (L_i,R_i) from AB, BA, CC, DD, EE "
                "with no two DD pairs adjacent, including the cyclic seam. Weight each assignment "
                "using the single folded word L_1...L_n R_n...R_1. The event is that more than "
                "cap pairs are EE."),
    "ont_m1": (5, 2, 19, 8, [2, 3, 4, 5, 6, 7],
               "Lineage. Sum over rooted ordered full binary trees with n leaves and each leaf "
               "labelled D or E independently in the enumeration. Label each internal node A, B, C "
               "if the left subtree has respectively fewer, equal, more leaves than the right. "
               "Use the preorder word (node, left, right). Count every tree even for repeated "
               "words. The event is height in edges strictly greater than cap."),
    "link_m1": (6, 3, 46, 18, [3, 4, 5, 6, 7, 8],
                "Shared chromosome cycles. Sum over permutations of n distinct labels having no "
                "fixed points. Assign A,B or C to every label. Consecutive labels in a permutation "
                "cycle must have different letters, including across the seam. Each assignment "
                "to each permutation contributes the PRODUCT over cycles of the trace of that cycle's "
                "word, following the permutation from the smallest label in that cycle. "
                "The event is that the longest cycle has more than cap labels."),
}


def predict(tid, systems, n, cap):
    values = {}
    for h, system in enumerate(systems):
        values[f"logZ_{h}"], values[f"event_{h}"] = _forecast(tid, system, n, cap)
    return values


def _case(tid, rng):
    d, k, n, cap, sizes, question = TASKS[tid]
    data, truth = generate(rng, d, k)
    data.update(n=n, cap=cap)
    estimates = recover(data)
    values = predict(tid, truth, n, cap)
    inferred = predict(tid, estimates, n, cap)
    if not all(abs(values[key]-inferred[key]) <= 1e-7 for key in values):
        raise ValueError("Unstable public reconstruction")
    # Supply short-history totals from group 0 for extrapolation controls.
    train = [([s], {"logZ_0": _forecast(tid, truth[0], s, cap)[0]}) for s in sizes]
    data["short"] = [[x[0], round(y["logZ_0"], 9)] for x, y in train]
    # Replace each operator by its mean eigenvalue, losing state dependence.
    pooled = [{a: [[trace(m[a])/d]] for a in LETTERS} for m in truth]
    shortcut = predict(tid, pooled, n, cap)
    return Case(
        tid, "L0_molecular_machinery" if tid.startswith("pol") else "L3_cellular_fate_ecm",
        PROMPT + question + " Use n and cap as given. For each group h report logZ_h, the natural "
        "log of total weight before the event restriction, and event_h, the probability of the "
        "event. short gives [smaller n, logZ_0] checks rounded to 9 decimals. "
        "This is a mathematical model only.",
        data, values, dict.fromkeys(values, 1e-5), inferred, shortcut, train, [n],
    )


def cases(seed):
    for tid in TASKS:
        rng = Random(f"{seed}:{tid}")
        for attempt in range(16):
            try:
                case = _case(tid, rng)
            except ValueError as exc:
                if attempt == 15:
                    raise ValueError(f"{tid}: no stable multiplex reconstruction in 16 attempts") from exc
                continue
            yield case
            break
