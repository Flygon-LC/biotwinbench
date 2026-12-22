"""Additional synthetic stress tests. The ordinary evidence generator remains frozen."""

from __future__ import annotations

from itertools import combinations
from math import erfc, fsum, sqrt
from random import Random

from . import evidence

SUITES = {k: evidence.SUITES[k] for k in ("causal", "replication", "unknowns")}


def _colliders(arrows):
    adjacent = {tuple(sorted(pair)) for pair in arrows}
    parents = {b: set() for _, b in arrows}
    for a, b in arrows:
        parents[b].add(a)
    return sorted(
        (a, b, c)
        for b, ps in parents.items()
        for a, c in combinations(sorted(ps), 2)
        if (a, c) not in adjacent
    )


def _graphs(case):
    """Orient by search, pruning forbidden v-structures and directed cycles."""
    links = case["unoriented"]
    adjacent = {tuple(sorted(pair)) for pair in case["fixed"] + links}
    required = {tuple(t) for t in case["colliders"]}
    incoming = {node: set() for node in case["covariance"]}
    for a, b in case["fixed"]:
        incoming[b].add(a)
    compulsory = {(u, v) for a, v, c in required for u in (a, c)}

    def visit(i):
        if i == len(links):
            yield tuple(sorted(incoming[case["exposure"]]))
            return
        u, v = links[i]
        for a, b in ((u, v), (v, u)):
            if (b, a) in compulsory:
                continue
            if any(
                tuple(sorted((p, a))) not in adjacent and (min(a, p), b, max(a, p)) not in required
                for p in incoming[b]
            ):
                continue
            ancestors = set()
            todo = [a]
            while todo:
                n = todo.pop()
                ancestors.add(n)
                todo.extend(incoming[n] - ancestors)
            if b in ancestors:
                continue
            incoming[b].add(a)
            yield from visit(i + 1)
            incoming[b].remove(a)

    yield from visit(0)


def _causal(rng, profile, level):
    size = 6 + level + profile % 2
    nodes = rng.sample([f"N{i:02d}" for i in range(10, 99)], size)
    x = nodes[1 + profile % 3]
    y = nodes[-1 - profile % 2]
    # Chordal backbone plus occasional longer arrows.
    edges = [
        (a, b)
        for i, a in enumerate(nodes)
        for j, b in enumerate(nodes)
        if 0 < j - i <= 2 or (j - i > 2 and rng.random() < (profile // 2) * 0.055)
    ]
    rng.shuffle(edges)
    withheld = min(len(edges) - 1, 7 + 2 * level + profile % 2)
    # Some histories establish time order around the exposure but still leave
    # the direction of other links unresolved.
    if profile in (1, 5, 8):
        edges.sort(key=lambda e: x in e)
        withheld = min(withheld, sum(x not in e for e in edges))
    fixed = [list(e) for e in edges[withheld:]]
    unknown = [sorted(e) for e in edges[:withheld]]
    basis = {}
    for node in nodes:
        weights = {a: rng.choice([-1, 1]) * rng.uniform(0.2, 0.85) for a, b in edges if b == node}
        vector = {k: fsum(v * basis[a].get(k, 0) for a, v in weights.items()) for k in basis}
        vector[node] = rng.uniform(0.75, 1.4)
        basis[node] = vector
    cov = {
        a: {b: fsum(w * basis[b].get(k, 0) for k, w in basis[a].items()) for b in sorted(nodes)}
        for a in sorted(nodes)
    }
    case = {
        "fixed": fixed,
        "unoriented": unknown,
        "exposure": x,
        "outcome": y,
        "covariance": cov,
        "colliders": [list(c) for c in _colliders(edges)],
    }
    parents = list(_graphs(case))
    effects = [0.0 if y in ps else evidence._slope(cov, x, y, ps) for ps in sorted(set(parents))]
    lo, hi = min(effects), max(effects)
    crude = cov[x][y] / cov[x][x]
    return (
        case,
        {
            "graphs": len(parents),
            "parent_sets": len(set(parents)),
            "min_effect": lo,
            "max_effect": hi,
            "identified": hi - lo <= 1e-7,
        },
        {"graphs": 1, "parent_sets": 1, "min_effect": crude, "max_effect": crude, "identified": True},
    )


def _fit(rows):
    """DerSimonian-Laird re-estimation on a subset of paired summaries."""
    effects, precision = [], []
    for n, a, b, s, t, r in rows:
        effects.append(b - a)
        precision.append(n / (s * s + t * t - 2 * r * s * t))
    total = fsum(precision)
    center = fsum(x * w for x, w in zip(effects, precision)) / total
    q = fsum(w * (x - center) ** 2 for x, w in zip(effects, precision))
    denom = total - fsum(w * w for w in precision) / total
    tau = max(0.0, (q - len(rows) + 1) / denom)
    weights = [1 / (1 / w + tau) for w in precision]
    mu = fsum(x * w for x, w in zip(effects, weights)) / fsum(weights)
    return mu, tau, erfc(abs(mu) * sqrt(fsum(weights) / 2))


def _analysis(study, skip=None):
    fits = {
        k: _fit([v[k] for site, v in study.items() if site != skip]) for k in next(iter(study.values()))
    }
    accepted = set()
    for i, k in enumerate(sorted(fits, key=lambda k: (fits[k][2], k))):
        if fits[k][2] > 0.05 / (len(fits) - i):
            break
        accepted.add(k)
    return fits, accepted


def _replication(rng, profile, level):
    n_sites = 5 + 2 * level + profile % 2
    signals = {f"E{i}": rng.uniform(-2, 2) for i in range(3 + level + profile % 3)}
    cohorts = []
    for wave in range(2):
        study = {}
        for i in range(n_sites):
            shock = rng.gauss(0, 0.35)
            rows = {}
            for k, signal in signals.items():
                shift = signal * (1.0 if not wave else 1.0 - profile * 0.035)
                delta = shift + shock + rng.gauss(0, 0.45)
                if i == 0 and k == "E0":
                    delta += rng.choice((-1, 1)) * rng.uniform(1.5, 3)
                a = rng.uniform(15, 40)
                rows[k] = [
                    rng.randint(9, 70),
                    round(a, 3),
                    round(a + delta, 3),
                    round(rng.uniform(1, 5), 3),
                    round(rng.uniform(1, 5), 3),
                    round(rng.uniform(-0.25, 0.92), 3),
                ]
            study[f"S{i}"] = rows
        cohorts.append(study)
    first, second = cohorts
    train, train_pass = _analysis(first)
    test, test_pass = _analysis(second)
    deletion = {site: _analysis(second, site) for site in second}

    def direction(x):
        return (x > 0) - (x < 0)

    ref, naive = {}, {}
    for k in signals:
        shift = train[k][0]
        fails = sorted(
            site
            for site, (fits, accepted) in deletion.items()
            if k not in accepted or direction(fits[k][0]) != direction(shift)
        )
        robust = k in train_pass and k in test_pass and shift * test[k][0] > 0 and not fails
        ref[k] = {
            "study": shift,
            "tau2": train[k][1],
            "accepted": k in train_pass,
            "repeat": test[k][0],
            "unstable": fails,
            "robust": robust,
        }
        naive_mu = fsum(v[k][2] - v[k][1] for v in first.values()) / n_sites
        naive[k] = {
            "study": naive_mu,
            "tau2": 0.0,
            "accepted": True,
            "repeat": naive_mu,
            "unstable": [],
            "robust": True,
        }
    return {"study": first, "independent": second}, {"endpoints": ref}, {"endpoints": naive}


def _robust(case):
    """A witness fault and a shared offset persist between past and future measurements."""
    possible = []
    for model, forecasts in case["models"].items():
        for fault in [None] + case["families"]:
            for offset in (-1, 0, 1):
                if all(
                    family == fault or abs(forecasts["past"][i] + offset - value) <= radius
                    for i, (family, value, radius) in enumerate(case["history"])
                ):
                    possible.append((model, fault, offset))
    survivors = sorted({m for m, _, _ in possible})
    outcomes = sorted({case["models"][m]["year20"] for m in survivors})
    if len(outcomes) <= 1:
        return survivors, outcomes, [] if outcomes else None
    probes = sorted(case["probes"])
    masks = set()
    for (m, f, d), (n, g, e) in combinations(possible, 2):
        a, b = case["models"][m], case["models"][n]
        if a["year20"] == b["year20"]:
            continue
        cover = 0
        for j, p in enumerate(probes):
            family, radius, _ = case["probes"][p]
            if family not in (f, g) and abs(a["future"][p] + d - b["future"][p] - e) > 2 * radius:
                cover |= 1 << j
        if not cover:
            return survivors, outcomes, None
        masks.add(cover)

    def key(bits):
        ids = [p for j, p in enumerate(probes) if bits >> j & 1]
        return sum(case["probes"][p][2] for p in ids), len(ids), ids

    best = min(key(bits) for bits in range(1, 1 << len(probes)) if all(bits & c for c in masks))
    return survivors, outcomes, best[-1]


def _unknowns(rng, profile, level):
    families = [f"F{i}" for i in range(4 + level)]
    history = [[f, rng.randint(15, 30), rng.randint(0, 1)] for f in families]
    history += [[rng.choice(families), rng.randint(15, 30), 1] for _ in range(profile % 4)]
    probes = {
        f"P{i:02d}": [families[i % len(families)], rng.choice([0, 1, 1]), rng.randint(1, 7)]
        for i in range(7 + level * 2 + profile % 2)
    }
    library = {}
    years = rng.sample(range(25, 70), 4)
    # Some cohorts have irreconcilable histories, a shared endpoint despite
    # parameter ambiguity, or two indistinguishable futures under family faults.
    design = rng.choice(("conflict", "shared", "twins", "ordinary", "ordinary", "ordinary"))
    for i, mid in enumerate(rng.sample(range(50), 6 + level + profile % 3)):
        bias = rng.randint(-1, 1)
        bad = rng.sample(families, rng.choice([0, 1, 1, 2, 2]))
        if design == "conflict" or (design == "shared" and i % 2):
            bad = rng.sample(families, 2)
        elif design == "shared" or (design == "twins" and i < 2):
            bad = [families[i % len(families)]]
        library[f"M{mid:02d}"] = {
            "past": [
                value - bias + (rng.choice([-7, 7]) if family in bad else rng.randint(-r, r))
                for family, value, r in history
            ],
            "year20": rng.choice(years),
            "future": {k: rng.randint(10, 19) for k in probes},
        }
        current = library[f"M{mid:02d}"]
        if design == "shared" and not i % 2:
            current["year20"] = years[0]
        if design == "twins" and i == 0:
            first, first_bias = current, bias
            first["year20"] = years[0]
        elif design == "twins" and i == 1:
            current["year20"] = years[1]
            for p, (family, radius, _) in probes.items():
                if family not in families[:2]:
                    current["future"][p] = (
                        first["future"][p] + first_bias - bias + rng.randint(-2 * radius, 2 * radius)
                    )
    case = {
        "models": dict(sorted(library.items())),
        "probes": probes,
        "families": families,
        "history": history,
    }
    survivors, outcomes, plan = _robust(case)
    status = (
        "contradiction"
        if not survivors
        else "resolved"
        if len(outcomes) == 1
        else "ambiguous"
        if plan is None
        else "measurable"
    )
    return (
        case,
        {"models": survivors, "year20": outcomes, "measure": plan, "status": status},
        {
            "models": sorted(library),
            "year20": sorted({v["year20"] for v in library.values()}),
            "measure": sorted(probes),
            "status": "measurable",
        },
    )


_INSTRUCTIONS = {
    "causal": {
        "prompt": "The lab knows a partially oriented graph of a linear Gaussian clock system "
        "with independent disturbances and no latent variables, and reports its population covariance. "
        "Complete the graph by orienting each pair in unoriented exactly once. fixed gives directed "
        "[parent,child] arrows. Admit only acyclic completions whose complete set of unshielded "
        "colliders is exactly colliders. A triple [a,b,c] with a<c denotes a->b<-c and no a-c edge. "
        "Count distinct admissible graphs (not topological orders) and distinct parent sets of the "
        "exposure. For each graph compute the outcome's total causal slope per unit exposure by "
        "linear regression adjusting for exposure parents. If the outcome is an exposure parent, "
        "take the effect as zero. Report the sharp minimum and maximum over the admissible graphs. "
        "identified means their difference is at most 1e-7.",
        "schema": {
            "graphs": "positive integer",
            "parent_sets": "positive integer",
            "min_effect": "float",
            "max_effect": "float",
            "identified": "boolean",
        },
    },
    "replication": {
        "prompt": "Audit heterogeneous paired studies. Each observation under a site and endpoint "
        "is [sample size n, initial mean a, final mean b, initial SD s, final SD t, within-pair "
        "correlation r]. Use d=b-a, variance v=(s^2+t^2-2*r*s*t)/n. For each endpoint fit a "
        "random-effects meta-analysis. With w=1/v and fixed mean m=sum(w*d)/sum(w), set "
        "tau2=max(0,(sum(w*(d-m)^2)-(number of sites-1))/(sum(w)-sum(w^2)/sum(w))). Use "
        "W=1/(v+tau2), mu=sum(W*d)/sum(W), two-sided p=erfc(abs(mu)*sqrt(sum(W)/2)). "
        "Apply Holm separately in each fit across all endpoints, sorting by (p, ID). Accept "
        "sequentially while p<=0.05/remaining endpoint count including the current one. Stop at "
        "the first failure. For each endpoint report study mu, study tau2 and study acceptance, "
        "then repeat mu for independent. Refit all independent endpoints and Holm after each "
        "possible single independent site deletion. List as unstable every deleted site yielding "
        "nonacceptance or a sign different from the full study mu, even if the study itself failed. "
        "robust means both full samples accepted, matching nonzero signs, and no unstable sites.",
        "schema": {
            "endpoints": {
                "<each endpoint ID>": {
                    "study": "float",
                    "tau2": "float",
                    "accepted": "boolean",
                    "repeat": "float",
                    "unstable": "sorted site IDs",
                    "robust": "boolean",
                }
            }
        },
    },
    "unknowns": {
        "prompt": "Panel histories contain correlated faults. Each possible world is a model, "
        "a constant calibration offset in {-1,0,1}, and either no faulty family or exactly one "
        "faulty family. These persist across past and future. History rows [family, reading, radius] "
        "align with each model's past array. Every trusted reading differs from prediction PLUS "
        "offset by at most radius. Faulty readings are unrestricted, independently at each probe. "
        "Keep all compatible worlds. Report surviving model IDs and distinct year20 forecasts "
        "(these are unaffected by calibration). A probe entry is [family,radius,cost]. Select "
        "the cheapest nonadaptive panel distinguishing every pair of compatible worlds with "
        "different forecasts. A pair is distinguished iff some selected probe is trusted in BOTH "
        "worlds and the two offset-adjusted future readings differ by strictly more than twice "
        "its radius. Minimize cost, then count, then sorted probe IDs lexicographically. Return "
        "contradiction if no worlds, resolved if one forecast, measurable if multiple forecasts "
        "can be distinguished, ambiguous otherwise. Use measure=[] for resolved and null for "
        "contradiction or ambiguous. All lists sorted and unique.",
        "schema": {
            "models": "model IDs",
            "year20": "integers",
            "status": ["contradiction", "resolved", "measurable", "ambiguous"],
            "measure": "probe IDs or null",
        },
    },
}


def make(suite: str, index: int, seed: int):
    if suite not in SUITES or type(index) is not int or not 0 <= index < 30:
        raise ValueError("Invalid stress suite or index")
    level, profile = divmod(index, 10)
    rng = Random(f"stress:{suite}:{index}:{seed}")
    factory = {"causal": _causal, "replication": _replication, "unknowns": _unknowns}[suite]
    cases = [factory(rng, (profile + j * 3) % 10, level) for j in range(2 + level)]
    return evidence._pack(suite, cases, _INSTRUCTIONS[suite])


def _check(item, fields):
    if not isinstance(item, dict) or set(item) != set(fields):
        raise ValueError("Missing or unexpected stress field")
    for k, kind in fields.items():
        if not (evidence._numeric(item[k]) if kind is float else type(item[k]) is kind):
            raise ValueError("Invalid stress result type")


def _hit(x, y):
    return abs(x - y) <= 1e-6


def evaluate(public, private, answer):
    suite = private["suite"]
    if suite == "unknowns":
        return evidence.evaluate(public, private, answer)
    _check(answer, {"results": list})
    rows = answer["results"]
    cases = public["cases"]
    if len(rows) != len(cases):
        raise ValueError("Incorrect number of stress records")
    scores = []
    for got, ref, case in zip(rows, private["reference"]["results"], cases, strict=True):
        if suite == "causal":
            _check(
                got,
                {
                    "graphs": int,
                    "parent_sets": int,
                    "min_effect": float,
                    "max_effect": float,
                    "identified": bool,
                },
            )
            if not 1 <= got["parent_sets"] <= got["graphs"] <= 2 ** len(case["unoriented"]):
                raise ValueError("Invalid completion counts")
            scores.append(
                (
                    sum(got[k] == ref[k] for k in ("graphs", "parent_sets", "identified")) / 3,
                    sum(_hit(got[k], ref[k]) for k in ("min_effect", "max_effect")) / 2,
                )
            )
        else:
            _check(got, {"endpoints": dict})
            if set(got["endpoints"]) != set(ref["endpoints"]):
                raise ValueError("Endpoint mismatch")
            study, independent = [], []
            for k, expected in ref["endpoints"].items():
                r = got["endpoints"][k]
                _check(
                    r,
                    {
                        "study": float,
                        "tau2": float,
                        "accepted": bool,
                        "repeat": float,
                        "unstable": list,
                        "robust": bool,
                    },
                )
                if r["tau2"] < 0 or not evidence._sorted_unique(r["unstable"], str, case["independent"]):
                    raise ValueError("Invalid heterogeneity or deletion list")
                study.extend(
                    (
                        _hit(r["study"], expected["study"]),
                        _hit(r["tau2"], expected["tau2"]),
                        r["accepted"] == expected["accepted"],
                    )
                )
                independent.extend(
                    (
                        _hit(r["repeat"], expected["repeat"]),
                        r["unstable"] == expected["unstable"],
                        r["robust"] == expected["robust"],
                    )
                )
            scores.append((sum(study) / len(study), sum(independent) / len(independent)))
    names = ("causality", "prediction") if suite == "causal" else ("discovery", "generalization")
    return {k: fsum(vals) / len(scores) for k, vals in zip(names, zip(*scores))}
