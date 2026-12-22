"""Inverse TeloBench cases. All lengths, clocks and spectral units are synthetic.

Each decoder consumes only public measurements. It requires a unique compatible
integer mechanism before projecting the held-out history. The calibration noise
is bounded and independent of the query.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from random import Random

from . import Case


class _AmbiguousPanel(ValueError):
    pass


def _measure(rng, stats):
    return {k: round(v + rng.uniform(-0.0019, 0.0019), 6) for k, v in stats.items()}


def _consistent(actual, observed):
    return all(abs(actual[k] - v) <= 0.002 for k, v in observed.items())


def _unique(candidates):
    items = list(candidates)
    if len(items) != 1:
        raise _AmbiguousPanel(f"Calibration admits {len(items)} mechanisms")
    return items[0]


def _training(data, prefix=""):
    return [(row["x"], {prefix + k: v for k, v in row["y"].items()}) for row in data["panel"]]


# 19. Work in integer end units so branch order and ties are portable.
def _daughter(ends, round_no, sister, pulse, extension, params):
    shift, rate, ceiling, trim = params
    after = [0] * 92
    removed = 0
    for i in range(46):
        j = 46 + (i + shift * round_no) % 46
        source, sink = (i, j) if i % 2 == sister else (j, i)
        moved = ends[source] * rate * pulse // 1000
        for idx, delta in ((source, -moved), (sink, moved)):
            raw = ends[idx] + delta + extension
            clipped = max(0, raw - ceiling) * trim // 4
            after[idx] = raw - clipped
            removed += clipped
    return after, removed


def _exchange(ends, x, params):
    depth, pulse, extension = x
    branches = [(ends, 0)]
    for r in range(1, depth + 1):
        children = []
        for parent, total in branches:
            for sister in (0, 1):
                child, loss = _daughter(parent, r, sister, pulse, extension, params)
                children.append((child, total + loss))
        branches = children
    n = len(branches)
    lengths = [v for child, _ in branches for v in child]
    minima = sorted(min(child) for child, _ in branches)
    mean = sum(lengths) / len(lengths)
    return {
        "mean": mean,
        "variance": sum((v - mean) ** 2 for v in lengths) / len(lengths),
        "short_q05": minima[(n - 1) // 20],
        "removed": sum(loss for _, loss in branches) / n,
        "low_share": sum(v < 80 for v in minima) / n,
    }


def _decode_exchange(data):
    # Invert sparse arm measurements directly, without developing a branch tree.
    def matches(profile, shift, rate, ceiling=None, trim=None):
        for end, observed in profile:
            i = end if end < 46 else (end - 46 - shift) % 46
            source = i if i % 2 == 0 else 46 + (i + shift) % 46
            delta = data["ends"][source] * rate // 250
            value = data["ends"][end] + (-delta if end == source else delta)
            if ceiling is not None:
                value += 44
                value -= max(0, value - ceiling) * trim // 4
            if abs(value - observed) > 0.002:
                return False
        return True

    routing = [(s, q) for s, q in product(range(1, 46), range(20, 29))
               if matches(data["low_probe"], s, q)]
    params = _unique((s, q, c, k) for s, q in routing
                     for c, k in product(range(126, 139), range(1, 4))
                     if matches(data["high_probe"], s, q, c, k))
    if not all(_consistent(_exchange(data["ends"], row["x"], params), row["y"]) for row in data["panel"]):
        raise ValueError("Inconsistent exchange measurements")

    # Replay the counterfactual in end order, calculating the trimming
    # ledger from conservation rather than adding local losses along paths.
    depth, pulse, extension = data["query"]
    shift, rate, ceiling, trim = params
    population = [data["ends"]]
    for r in range(1, depth + 1):
        children = []
        for parent in population:
            for sister in (0, 1):
                child = []
                for j, original in enumerate(parent):
                    a = j if j < 46 else (j - 46 - r * shift) % 46
                    donor = a if (a + sister) % 2 == 0 else 46 + (a + r * shift) % 46
                    amount = rate * pulse * parent[donor] // 1000
                    v = original + extension + (amount if donor != j else -amount)
                    child.append(v - (trim * max(0, v - ceiling) // 4))
                children.append(child)
        population = children
    n = len(population)
    total = sum(map(sum, population))
    mean = total / (92 * n)
    minima = sorted(map(min, population))
    return dict(shift=shift, rate=rate, ceiling=ceiling, trim=trim, mean=mean,
                variance=sum(v*v for p in population for v in p) / (92*n) - mean*mean,
                short_q05=minima[(n+19)//20 - 1], low_share=sum(m < 80 for m in minima) / n,
                removed=sum(data["ends"]) + 92*depth*extension - total / n)


def _exchange_answer(data, params):
    return dict(zip(("shift", "rate", "ceiling", "trim"), params)) | _exchange(
        data["ends"], data["query"], params
    )


def _exchange_case(rng):
    ends = [rng.randint(89, 111) for _ in range(92)]
    params = rng.randint(1, 45), rng.randint(20, 28), rng.randint(126, 138), rng.randint(1, 3)
    data = {"ends": ends, "query": [6, 5, 5]}
    for name, ext in (("low_probe", 0), ("high_probe", 44)):
        child, _ = _daughter(ends, 1, 0, 4, ext, params)
        data[name] = [[i, _measure(rng, {"v": child[i]})["v"]] for i in rng.sample(range(92), 36)]
    data["panel"] = [
        {"x": x, "y": _measure(rng, _exchange(ends, x, params))}
        for x in ([1, 2, 4], [2, 1, 7], [3, 2, 3], [3, 1, 9], [4, 3, 4], [4, 2, 7], [5, 2, 6])
    ]
    values = _exchange_answer(data, params)
    recovered = _decode_exchange(data)
    shortcut = values | _exchange(ends, data["query"], (params[0], 0, *params[2:]))
    return Case(
        "telo_x19", "L0_molecular_machinery",
        "Reconstruct a synthetic 92-end telomere reset tree. Rows x and query give depth, exchange "
        "pulse and extension. At one-based round r each cell yields sisters numbered 0 and 1. "
        "In each, pair A end i (0..45) with B end 46 plus the residue of i + r times shift modulo "
        "46. Here and below the residue applies to the whole sum. A donates if i has the sister's "
        "parity, otherwise B donates. Transfer rate times pulse parts per thousand of each donor's "
        "old length to its partner, rounding down the amount transferred. Next extend every end, "
        "then remove trim quarters of each end's positive excess above ceiling, rounding down "
        "the amount removed. Children start the next round from these final lengths. Unknown "
        "integers are shift 1..45, rate 20..28, ceiling 126..138 and trim 1..3. Probe pairs give "
        "[global end index, reading] in sister 0 after one round at pulse 4, with extension 0 "
        "(low) or 44 (high). All y and probe readings have absolute errors at most 0.002. "
        "Infer the four integers and forecast noiseless query statistics. Pool all terminal ends "
        "for mean and population variance. Among terminal cells, short_q05 is the nearest-rank "
        "5th percentile (ceil of 0.05 times count, one-based) of each cell's shortest end, "
        "low_share the fraction whose shortest is strictly below 80, and removed the average "
        "cumulative amount trimmed from all ends along a root-to-cell path.",
        data, values, {k: 1e-6 for k in values}, recovered, shortcut, _training(data), data["query"],
        ["Synthetic extension of TeloBench telo_x3, telo_x11 and telo_x15."],
    )

# 20. A tag is attached to locus zero. A recombinant can lose the tag and
# still transmit the short distal ends from its tagged homolog.
def _gamete(parent, start, stop, side, age, params):
    left, right, bonus, charge, _ = params
    retention = left if side == 0 else right
    delta = side * age * bonus - charge * int(any(h[0] for h in parent))
    segment = parent[start][1][:stop] + parent[1 - start][1][stop:]
    child = []
    for length, mark in segment:
        retained = mark * retention // 8
        new = length + delta - retained
        child.append((new, retained + max(0, 100 - new) // 8))
    return parent[start][0], child


def _pedigree(data, history, params):
    # All paths have the same depth. Integer multiplicities postpone
    # normalization until after conditioning on the final generation's tag.
    paths = [(data["founder"], 1)]
    weights = data["kernels"][params[-1]]
    for generation, (side, age, fresh) in enumerate(history):
        paths_next = []
        other = data["partners"][fresh]
        for parent, count in paths:
            for start in (0, 1):
                if generation + 1 == len(history) and parent[start][0]:
                    continue
                for stop, w in enumerate(weights, start=1):
                    h = _gamete(parent, start, 2 * stop, side, age, params)
                    paths_next.append(((h, other) if side == 0 else (other, h), count * w))
        paths = paths_next
    total = sum(w for _, w in paths)
    lengths = memory = shortest = early = 0
    for pair, w in paths:
        bottom = 1000
        for _, ends in pair:
            for length, mark in ends:
                lengths += w * length
                memory += w * mark
                bottom = min(bottom, length)
        shortest += w * bottom
        early += w * int(bottom <= 72)
    return {"mean": lengths / (24 * total), "memory": memory / (24 * total),
            "shortest": shortest / total, "early": early / total}


def _pedigree_answer(data, params):
    out = dict(zip(("keep_L", "keep_R", "bonus", "charge", "kernel"), params))
    for label, history in data["query"].items():
        out.update({label + "_" + k: v for k, v in _pedigree(data, history, params).items()})
    return out


def _decode_pedigree(data):
    # In a single-generation untagged observation the starting haplotype is
    # known. Sum its six cut-specific measurements directly to fit each side.
    def fits(row, keep, bonus, charge, kernel):
        side, age, fresh = row["x"]
        partner = data["partners"][fresh][1]
        weights = data["kernels"][kernel]
        moment = load = minimum = early = 0
        for cut, weight in enumerate(weights, start=1):
            ends = list(partner)
            for j in range(12):
                old, mark = data["founder"][int(j < cut * 2)][1][j]
                rem = (keep * mark) >> 3
                length = old - charge - rem + side * age * bonus
                ends.append((length, rem + max(100 - length, 0) // 8))
            moment += weight * sum(v for v, _ in ends)
            load += weight * sum(m for _, m in ends)
            bottom = min(v for v, _ in ends)
            minimum += weight * bottom
            early += weight * int(bottom <= 72)
        n = sum(weights)
        return _consistent({"mean": moment / (24 * n), "memory": load / (24 * n),
                            "shortest": minimum / n, "early": early / n}, row["y"])

    def candidates():
        for left, charge, kernel in product(range(2, 8), range(4, 9), range(3)):
            if not all(fits(row, left, 0, charge, kernel) for row in data["panel"] if row["x"][0] == 0):
                continue
            for right, bonus in product(range(2, 8), range(1, 4)):
                if all(fits(row, right, bonus, charge, kernel) for row in data["panel"] if row["x"][0] == 1):
                    yield left, right, bonus, charge, kernel

    keep_l, keep_r, bonus, charge, kernel = _unique(candidates())
    out = dict(keep_L=keep_l, keep_R=keep_r, bonus=bonus, charge=charge, kernel=kernel)
    weights = data["kernels"][kernel]
    for label, history in data["query"].items():
        moments = Counter()

        def visit(depth, pair, mass):
            if depth == len(history):
                if pair[0][0] or pair[1][0]:
                    return
                lengths, marks = zip(*[end for _, strand in pair for end in strand])
                moments["mass"] += mass
                moments["mean"] += mass * sum(lengths) / 24
                moments["memory"] += mass * sum(marks) / 24
                moments["shortest"] += mass * min(lengths)
                moments["early"] += mass * int(min(lengths) <= 72)
                return
            side, age, partner = history[depth]
            # Transform entire parental homologs before drawing the crossover.
            cost = charge * max(pair[0][0], pair[1][0]) - side * age * bonus
            strands = []
            for _, strand in pair:
                updated = []
                for v, m in strand:
                    rem = m * (keep_l, keep_r)[side] // 8
                    v -= rem + cost
                    updated.append((v, rem + max(0, (100 - v) // 8)))
                strands.append(updated)
            for j, w in enumerate(weights):
                end = 2*j + 2
                for i in (0, 1):
                    child = [data["partners"][partner]] * 2
                    child[side] = pair[i][0], strands[i][:end] + strands[1-i][end:]
                    visit(depth+1, child, mass*w)

        visit(0, data["founder"], 1)
        out.update({label + "_" + k: v / moments["mass"] for k, v in moments.items() if k != "mass"})
    return out


def _pedigree_case(rng):
    def homolog(lo, hi, tag=0):
        return [tag, [[rng.randint(lo, hi), rng.randint(4, 13)] for _ in range(12)]]

    data = {
        "founder": [homolog(79, 99, 1), homolog(99, 114)],
        "partners": [homolog(90, 118) for _ in range(3)],
        "kernels": [[1, 1, 1, 1, 1, 1], [1, 2, 1, 2, 1, 2], [3, 2, 1, 1, 2, 3]],
        "query": {"LRL": [[0, 1, 0], [1, 2, 1], [0, 3, 2]],
                  "RLR": [[1, 1, 0], [0, 2, 1], [1, 3, 2]]},
    }
    params = rng.randint(2, 7), rng.randint(2, 7), rng.randint(1, 3), rng.randint(4, 8), rng.randrange(3)
    data["panel"] = [
        {"x": x, "y": _measure(rng, _pedigree(data, [x], params))}
        for x in ([0, 0, 0], [0, 2, 1], [0, 3, 2], [1, 0, 0], [1, 1, 2], [1, 2, 1], [1, 3, 0])
    ]
    values = _pedigree_answer(data, params)
    recovered = _decode_pedigree(data)
    # Retain every length and the correct crossover law, but erase all marks.
    shortcut = values | _pedigree_answer(data, (0, 0, *params[2:]))
    shortcut.update(keep_L=params[0], keep_R=params[1])
    return Case(
        "telo_x20", "L1_regulatory_epigenome",
        "Infer a synthetic reciprocal telomere pedigree from one-generation conditional summaries. "
        "A parent has two ordered homologs, each [tag, 12 [length, mark] pairs]. Each row x gives "
        "[side (L=0, R=1), age index, partner index]. Start each panel row at the founder and "
        "generate one child. Pick either starting homolog equally, then independently choose "
        "the prefix length 2,4,6,8,10,12 with relative weights from one common hidden row of "
        "kernels. Copy this prefix (including its locus-zero tag) and the remaining suffix from "
        "the opposite homolog. At each copied locus retain keep_L or keep_R eighths of its old "
        "mark, per side, rounded down. Reduce the old length by the retained mark and also by "
        "charge if either homolog of the parent is tagged, even if the tag was lost. Add bonus "
        "times age on R only. The new mark is the retained part plus one per complete 8 units "
        "of final length below 100. Place this recombinant on the specified side of the child, "
        "and the specified partner homolog unmodified on the other side. Indices are zero-based. "
        "Unknown integers are keep_L and keep_R in 2..7, bonus 1..3, charge 4..8 and kernel "
        "(index 0..2). Each y reading is within 0.002 of a conditional expectation. For each "
        "query history repeat with the previous child as parent, redrawing independently. "
        "Condition only at the end of a history on having no tag, including for panel rows. "
        "Forecast the exact conditional expectations of mean length and mean mark (memory) "
        "over 24 ends, minimum length (shortest) and indicator that minimum is at most 72 "
        "(early). Prefix query statistics with the history name and underscore.",
        data, values, {k: 1e-6 for k in values}, recovered, shortcut,
        [([1, *x, *x], y) for x, y in _training(data, "LRL_")],
        [3, *data["query"]["LRL"][0], *data["query"]["LRL"][-1]],
        ["Synthetic extension of TeloBench telo_x12 and OntogenyBench ont_24."],
    )


# 21. Compress identical tip histories by their current strand debts and polarity.
def _branches(x, params):
    tissue, period, phase, ticks = x
    offset, gain, leading, lagging, swap, cap = params
    gate = offset + gain * tissue
    tips = {(0, 0, 0): 1}
    ll = gg = mixed = chromatid = lost = 0
    for t in range(ticks):
        new = Counter()
        for (polarity, a, b), n in tips.items():
            if (t + phase) % period == polarity:
                new[polarity, a, b] += n
                continue
            if t < gate:
                new[0, 0, 0] += n
                new[1, 0, 0] += n
                continue
            c, d = (b, a) if swap else (a, b)
            for label, left, right in ((0, a + leading, b + 1), (1, c + 1, d + lagging)):
                ll += n * left * left
                gg += n * right * right
                mixed += n * 2 * left * right
                chromatid += n * abs(left - right)
                if max(left, right) >= cap:
                    lost += n
                else:
                    new[label, left, right] += n
        tips = new
    fragile = sum(n for (_, a, b), n in tips.items() if max(a, b) + 3 >= cap)
    return {"lead_lead": ll, "lag_lag": gg, "mixed": mixed, "chromatid": chromatid,
            "retired": lost, "remaining": sum(tips.values()), "fragile": fragile}


def _branch_answer(data, params):
    offset, gain, *_ = params
    return dict(zip(("offset", "gain", "leading", "lagging", "swap", "cap"), params)) | {
        "shutoff": offset + gain * data["query"][0],
    } | _branches(data["query"], params)


def _decode_branches(data):
    early = [r for r in data["panel"] if r["x"][-1] == 5]
    late = [r for r in data["panel"] if r["x"][-1] != 5]

    def candidates():
        # The two early panels never retire a tip and do not vary tissue
        # code. Their cumulative spectra isolate the local process.
        for base, lead, lag, swap in product(range(2, 5), range(2, 6), range(2, 6), range(2)):
            if lead == lag:
                continue
            if not all(_consistent(_branches(row["x"], (base, 1, lead, lag, swap, 100)), row["y"])
                       for row in early):
                continue
            for gain, cap in product(range(1, 3), range(17, 25)):
                params = (base, gain, lead, lag, swap, cap)
                if all(_consistent(_branches(row["x"], params), row["y"]) for row in late):
                    yield params

    # Verify the held-out tip census by expanding each lineage separately.
    offset, gain, leading, lagging, swap, cap = _unique(candidates())
    tissue, period, phase, ticks = data["query"]
    gate = offset + gain * tissue
    tips = [(0, 0, 0)]
    ll = gg = mixed = chromatid = retired = 0
    for t in range(ticks):
        born = []
        for label, a, b in tips:
            if (t + phase - label) % period == 0:
                born.append((label, a, b))
                continue
            for side in (0, 1):
                x, y = (b, a) if side and swap else (a, b)
                if t >= gate:
                    x += 1 if side else leading
                    y += lagging if side else 1
                ll += x**2
                gg += y**2
                mixed += (x+y)**2 - x**2 - y**2
                chromatid += abs(x-y)
                if x < cap and y < cap:
                    born.append((side, x, y))
                else:
                    retired += 1
        tips = born
    return dict(offset=offset, gain=gain, leading=leading, lagging=lagging, swap=swap,
                cap=cap, shutoff=gate, lead_lead=ll, lag_lag=gg, mixed=mixed,
                chromatid=chromatid, retired=retired, remaining=len(tips),
                fragile=sum(a >= cap-3 or b >= cap-3 for _, a, b in tips))


def _branch_case(rng):
    rates = rng.sample(range(2, 6), 2)
    params = (rng.randint(2, 4), rng.randint(1, 2), *rates, rng.randrange(2), rng.randint(17, 24))
    data = {"panel": [], "query": [2, 5, 1, 13]}
    for x in ([0, 3, 0, 5], [0, 4, 2, 5], [1, 5, 1, 8], [3, 4, 0, 11],
              [1, 4, 3, 12], [0, 6, 0, 12], [0, 5, 2, 11], [3, 5, 3, 14]):
        stats = _branches(x, params)
        if x[-1] == 5:
            del stats["fragile"]
        data["panel"].append({"x": x, "y": _measure(rng, stats)})
    values = _branch_answer(data, params)
    recovered = _decode_branches(data)
    midpoint = sum(rates) / 2
    shortcut = _branches(data["query"], (*params[:2], midpoint, midpoint, *params[4:]))
    train = [(x, {k: v for k, v in y.items() if k != "fragile"}) for x, y in _training(data)]
    return Case(
        "telo_x21", "L4_organ_systems",
        "A synthetic tissue has branching tips with leading and lagging telomere debts. Each "
        "independent panel x is [tissue code, period, phase, ticks]. Start from one polarity-0 "
        "tip with both debts zero. Iterate ticks starting at zero. A tip waits unchanged for "
        "one tick if the residue of tick plus phase modulo period equals its polarity, "
        "otherwise replace it with daughters of polarities 0 and 1. Before the shutoff tick "
        "(offset plus gain times tissue code), all debts stay zero. From shutoff onward, "
        "daughter 0 inherits both debts in order then adds leading to the first and 1 to the "
        "second. Daughter 1 inherits the parent's debts reversed if swap is 1, otherwise in "
        "order, then adds 1 to the first and lagging to the second. For every newborn, add "
        "the squared first and squared second debts to lead_lead and lag_lag, twice their "
        "product to mixed and their absolute difference to chromatid. These fusion-spectrum "
        "counters are cumulative and include daughters immediately retired when either debt "
        "reaches or exceeds cap. Retired tips disappear. Count all such retirements and count "
        "tips remaining after the last tick, including waiting tips. Of those remaining, fragile "
        "counts tips that would retire if both debts rose by 3. Every reported y is within "
        "0.002 of its value. Fit shared integers offset 2..4, gain 1..2, distinct leading and "
        "lagging in 2..5, swap 0 or 1, cap 17..24. Predict query shutoff and noiseless counters.",
        data, values, {k: 0 for k in values}, recovered, shortcut, train, data["query"],
        ["Synthetic extension of TeloBench telo_x14 and OntogenyBench ont_18."],
    )


def cases(seed: int) -> list[Case]:
    """Regenerate ambiguous calibrations without changing other task streams."""
    output = []
    for make in (_exchange_case, _pedigree_case, _branch_case):
        rng = Random(f"{seed}-{make.__name__}")
        for _ in range(64):
            try:
                case = make(rng)
            except _AmbiguousPanel:
                continue
            if case.id == "telo_x19":
                ends = case.observations["ends"]
                if case.values["short_q05"] >= min(ends) or case.values["mean"] <= sum(ends) / 92:
                    continue
            if case.id == "telo_x21" and not (case.values["retired"] and case.values["remaining"]):
                continue
            output.append(case)
            break
        else:
            raise ValueError(f"No identifiable panel for {make.__name__}")
    return output
