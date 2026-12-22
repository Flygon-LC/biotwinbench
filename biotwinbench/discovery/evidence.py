"""Synthetic evidence challenges. No patient data or real treatment recommendations."""

from __future__ import annotations

from itertools import combinations, product
from math import fsum, isfinite, log
from random import Random
from statistics import mean
from typing import Any

SUITES = {
    "causal": "CausalAgingBench",
    "replication": "ReplicationBench",
    "unknowns": "UnknownUnknownsBench",
    "multimodal": "MultimodalAgingBench",
}
Record = dict[str, Any]


def _subsets(items):
    for n in range(len(items) + 1):
        yield from combinations(items, n)


def _adjustment(edges, latent, x, y):
    """Minimum backdoor set via ancestral moral graph after deleting arrows from x."""
    descendants = {x}
    # Paths below exposure cannot supply adjustment variables.
    while True:
        larger = descendants | {b for a, b in edges if a in descendants}
        if larger == descendants:
            break
        descendants = larger
    parents = {v: set() for edge in edges for v in edge}
    for a, b in edges:
        if a != x:
            parents[b].add(a)
    # Any minimum-size adjustment set is in the ancestral graph of X, Y.
    ancestors = {x, y}
    while True:
        larger = ancestors.union(*(parents[v] for v in ancestors))
        if larger == ancestors:
            break
        ancestors = larger
    graph = {v: set() for v in ancestors}
    for v in ancestors:
        for a, b in combinations(parents[v] | {v}, 2):
            graph[a].add(b)
            graph[b].add(a)
    candidates = sorted(ancestors - descendants - {y} - set(latent))
    for blocked in _subsets(candidates):
        seen = {x}
        todo = [x]
        while todo:
            for nxt in graph[todo.pop()] - seen - set(blocked):
                seen.add(nxt)
                todo.append(nxt)
        if y not in seen:
            return list(blocked)
    return None


def _slope(cov, x, y, adjust):
    """Schur complement, using the supplied covariance matrix only."""
    partial = {a: row.copy() for a, row in cov.items()}
    for k in adjust:
        others = [a for a in partial if a != k]
        partial = {
            a: {b: partial[a][b] - partial[a][k] * partial[k][b] / partial[k][k] for b in others}
            for a in others
        }
    return partial[x][y] / partial[x][x]


# Source graph positions in topological order, with hidden nodes sampled separately.
_FORKS = (
    ("ab ax by", ""),
    ("ab ac bx cy", "a"),
    ("ax ay bx by", "b"),
    ("ax bx bc cy", ""),
    ("ab cd bx dy ay cx", ""),
    ("ab bx ay cy cx", "a"),
    ("ax by ac bc", ""),
    ("ab bc cx ay dy dx", "b"),
    ("ax ay ab bc cy", "a"),
    ("ac bc cx ay by dx", ""),
)


def _graph(rng, profile, level):
    pattern, latent = _FORKS[profile]
    arcs = pattern.split() + ["xy", "xm", "my", "xs", "ys", "iz"]
    if level >= 1:
        arcs += ["ij", "jx", "ky", "kj", "kz", "zs", "mn", "ny"]
    if level == 2:
        arcs += ["uf", "uh", "fx", "hy", "fj", "hn", "fp", "kp"]
        latent += "u"
    if rng.random() < 0.15:
        arcs += ["qx", "qy"]
        latent += "q"
    nodes = sorted(set("".join(arcs)))
    names = dict(zip(nodes, rng.sample([f"V{i:02d}" for i in range(10, 99)], len(nodes))))
    edges = [[names[u], names[v]] for u, v in arcs]
    rng.shuffle(edges)
    latent = sorted(names[v] for v in latent)
    x, y = names["x"], names["y"]
    # Structural equations expanded on independent disturbances.
    coeff = {(a, b): rng.choice((-1, 1)) * rng.randint(2, 9) / 10 for a, b in edges}
    basis = {}
    for v in _topological(edges):
        parents = [a for a, b in edges if b == v]
        basis[v] = {k: fsum(coeff[a, v] * basis[a].get(k, 0) for a in parents) for k in basis}
        basis[v][v] = rng.randint(5, 15) / 10
    observed = sorted(set(basis) - set(latent))
    cov = {
        a: {b: fsum(w * basis[b].get(k, 0) for k, w in basis[a].items()) for b in observed}
        for a in observed
    }
    adjust = _adjustment(edges, latent, x, y)
    effect = None if adjust is None else _slope(cov, x, y, adjust)
    # Independent check using the coefficient of X's structural disturbance.
    if effect is not None and abs(effect - basis[y][x] / basis[x][x]) > 1e-7:
        raise ArithmeticError("Backdoor adjustment does not recover structural slope")
    packet = {
        "arrows": edges,
        "unobserved": latent,
        "exposure": x,
        "outcome": y,
        "observed_covariance": cov,
    }
    crude = _slope(cov, x, y, [])
    return (
        packet,
        {"adjust": adjust, "crude": crude, "effect": effect},
        {"adjust": [], "crude": crude, "effect": crude},
    )


def _topological(edges):
    left = {v for edge in edges for v in edge}
    while left:
        roots = left - {b for a, b in edges if a in left}
        if not roots:
            raise ValueError("Unexpected cycle")
        yield from sorted(roots)
        left -= roots


def _causal(rng, profile, level):
    cases = [
        _graph(rng, p, level)
        for p in [profile] + rng.sample([p for p in range(10) if p != profile], 3 + level)
    ]
    rng.shuffle(cases)
    return _pack(
        "causal",
        cases,
        {
            "prompt": "Each cohort describes an independent linear aging-clock model with additive "
            "independent errors. Arrows are [parent,child]. Report the crude regression "
            "slope of outcome on exposure. For total effects use only the backdoor criterion: "
            "remove outgoing exposure arrows and d-separate exposure and outcome using "
            "observed nodes other than the endpoints or descendants of exposure in the original "
            "graph. Choose the smallest set, breaking ties by lexicographic order of sorted IDs. "
            "Estimate the adjusted population slope from the covariance. If no backdoor set "
            "exists, use null for both adjust and effect, even if other methods might apply.",
            "schema": {
                "adjust": "sorted IDs, [] for no adjustment, or null",
                "crude": "float",
                "effect": "float or null",
            },
        },
    )


_TRANSFORMS = (
    ("b-a", lambda a, b, c, d, t: b - a),
    ("log(b/a)", lambda a, b, c, d, t: log(b / a)),
    ("(b-a)-(d-c)", lambda a, b, c, d, t: (b - a) - (d - c)),
    ("(b/a)/(d/c)-1", lambda a, b, c, d, t: (b / a) / (d / c) - 1),
    ("(b-a)/c", lambda a, b, c, d, t: (b - a) / c),
    ("abs(b-c)-abs(a-c)", lambda a, b, c, d, t: abs(b - c) - abs(a - c)),
    ("2*(b-a)/(b+a)", lambda a, b, c, d, t: 2 * (b - a) / (b + a)),
    ("log(b/a)-log(d/c)", lambda a, b, c, d, t: log(b / a) - log(d / c)),
    ("(b-a)/t", lambda a, b, c, d, t: (b - a) / t),
    ("((b-a)-(d-c))/t", lambda a, b, c, d, t: ((b - a) - (d - c)) / t),
)
_AUDITS = ("correct", "row_weighted", "best_sites_only", "include_qc_failures", "absolute_effect")


def _trial(rng, transform, level, signal):
    rows, groups = [], []
    for site in range(6 + 2 * level):
        site_delta = signal + rng.gauss(0, 3.5)
        valid = []
        for row_index in range(rng.randint(3, 5 + 2 * level)):
            qc = row_index > 0
            a, c = rng.randint(25, 65), rng.randint(28, 68)
            b = max(2, round(a + site_delta + rng.gauss(0, 2.5) + (0 if qc else 12), 3))
            d, t = round(c + rng.gauss(0, 2), 3), rng.randint(2, 6)
            rows.append([site, int(qc), a, b, c, d, t])
            if qc:
                valid.append(transform(a, b, c, d, t))
        groups.append(valid)
    rng.shuffle(rows)
    effects = [mean(g) for g in groups]
    estimate = mean(effects)
    # Exactly two-sided, exhaustive sign flips at the independent site level.
    bound = abs(fsum(effects)) - 1e-10
    p = sum(
        abs(fsum(s * x for s, x in zip(signs, effects))) >= bound
        for signs in product((-1, 1), repeat=len(effects))
    ) / 2 ** len(effects)
    return rows, effects, estimate, p


def _audit(rng, profile, level):
    formula, transform = _TRANSFORMS[profile]
    signal = rng.choice((-1, 1)) * rng.uniform(0.5, 7)
    rows, effects, estimate, p = _trial(rng, transform, level, signal)
    independent, _, replica, p2 = _trial(rng, transform, level, signal * rng.choice([-1, 0, 1, 1]))
    pooled = mean(transform(*r[2:]) for r in rows if r[1])
    values = [
        estimate,
        pooled,
        mean(sorted(effects)[2:]),
        mean(mean(transform(*r[2:]) for r in rows if r[0] == i) for i in range(len(effects))),
        mean(map(abs, effects)),
    ]
    # Never demand the analyst distinguish two numerically equivalent pipelines.
    options = [
        i for i, v in enumerate(values) if all(i == j or abs(v - w) > 1e-6 for j, w in enumerate(values))
    ]
    if not options:
        return _audit(rng, profile, level)
    issue = rng.choice(options)
    report = round(values[issue], 8)
    packet = {"endpoint": formula, "analyst_report": report, "study": rows, "independent": independent}
    reference = {
        "pipeline": _AUDITS[issue],
        "estimate": estimate,
        "p": p,
        "repeat": replica,
        "repeat_p": p2,
        "replicates": estimate * replica > 0 and max(p, p2) <= 0.05,
    }
    naive = {
        "pipeline": "correct",
        "estimate": report,
        "p": 0.05,
        "repeat": report,
        "repeat_p": 0.05,
        "replicates": True,
    }
    return packet, reference, naive


def _replication(rng, profile, level):
    cases = [_audit(rng, (profile + j * 3) % 10, level) for j in range(2 + level)]
    return _pack(
        "replication",
        cases,
        {
            "prompt": "Audit synthetic paired aging-index reports. Rows are [site,qc,a,b,c,d,t]. "
            "Use natural logarithms. The registered estimate is the unweighted mean of site "
            "means of the specified row endpoint using only qc=1. Identify which pipeline "
            "produced analyst_report on study (rounded to 8 decimals). Alternatives change "
            "one step: row_weighted pools valid rows, best_sites_only discards the two "
            "lowest site means, include_qc_failures uses all rows within sites, absolute_effect "
            "averages absolute site means. Compute both registered estimates and their exact "
            "two-sided site-level sign-flip p-values. Include all sign vectors and count "
            "absolute sums >= observed absolute sum minus 1e-10. The finding replicates "
            "iff both p-values <=0.05 and registered estimates have the same nonzero sign.",
            "schema": {
                "pipeline": list(_AUDITS),
                "estimate": "study float",
                "p": "study float",
                "repeat": "independent float",
                "repeat_p": "independent float",
                "replicates": "boolean",
            },
        },
    )


def _plan(survivors, probes):
    """Exact minimum-cost cover of all pairs that imply different outcomes."""
    if not survivors:
        return "contradiction", None
    pairs = {
        (a, b) for a, b in combinations(survivors, 2) if survivors[a]["year20"] != survivors[b]["year20"]
    }
    if not pairs:
        return "resolved", []
    cover = {}
    for name, spec in probes.items():
        cover[name] = {
            (a, b)
            for a, b in pairs
            if abs(survivors[a]["signals"][name] - survivors[b]["signals"][name]) > 2 * spec["error"]
        }
    candidates = (
        (sum(probes[x]["cost"] for x in plan), len(plan), plan)
        for plan in _subsets(sorted(probes))
        if set().union(*(cover[x] for x in plan)) >= pairs
    )
    best = min(candidates, default=None)
    return ("ambiguous", None) if best is None else ("measurable", list(best[2]))


def _unknown_case(rng, profile, level):
    # Distinct change points, observation windows and outlier budgets.
    n_history = 5 + profile % 5 + 2 * level
    failures = level + profile // 5
    common = [rng.randint(25, 65)]
    for _ in range(n_history - 1):
        common.append(common[-1] + rng.randint(-4, 7))
    fields = rng.sample(range(n_history), n_history - 1)
    history = [None] * n_history
    for i in fields:
        history[i] = common[i] + rng.randint(-1, 1)
    category = rng.choice(["ambiguous", "resolved", "contradiction", "measurable", "measurable"])
    m = rng.randint(3, 5 + level)
    # Build several observably equivalent models and others with excessive residuals.
    probes = {
        f"P{i}": {"cost": rng.randint(1, 8), "error": rng.choice([0, 1, 1, 2])}
        for i in range(5 + 2 * level)
    }
    library = {}
    ids = rng.sample([f"M{i:02d}" for i in range(30)], m + 3 + level)
    years = rng.sample(range(41, 100), 3 + level)
    for j, model in enumerate(ids):
        allowed = j < m and category != "contradiction"
        errors = rng.randint(0, failures) if allowed else rng.randint(failures + 1, len(fields))
        bad = rng.sample(fields, errors)
        predicted = [v + rng.choice((-5, 5)) if i in bad else v for i, v in enumerate(common)]
        if category == "resolved" and allowed:
            target = years[0]
        else:
            target = years[j] if j < 2 else rng.choice(years)
        library[model] = {
            "history": predicted,
            "year20": target,
            "signals": {k: rng.randint(0, 8) for k in probes},
        }
    if category == "ambiguous":
        library[ids[1]]["signals"] = library[ids[0]]["signals"].copy()
    # Some nominally measurable cases are also ambiguous under noise. Infer from the data.
    library = dict(sorted(library.items()))
    survivors = {
        k: v
        for k, v in library.items()
        if sum(o is not None and abs(o - y) > 1 for o, y in zip(history, v["history"])) <= failures
    }
    status, plan = _plan(survivors, probes)
    packet = {"observed": history, "max_outliers": failures, "models": library, "probes": probes}
    reference = {
        "models": sorted(survivors),
        "status": status,
        "measure": plan,
        "year20": sorted({v["year20"] for v in survivors.values()}),
    }
    naive = {
        "models": list(library),
        "status": "measurable",
        "measure": sorted(probes),
        "year20": sorted({v["year20"] for v in library.values()}),
    }
    return packet, reference, naive


def _unknowns(rng, profile, level):
    cases = [_unknown_case(rng, (profile + j * 3) % 10, level) for j in range(4 + level)]
    return _pack(
        "unknowns",
        cases,
        {
            "prompt": "Adjudicate year-20 aging-index forecasts from competing models. Keep models "
            "with at most max_outliers observed readings more than 1 unit from the model's "
            "history. Ignore nulls. List all surviving IDs and distinct possible year20 values. "
            "Status contradiction means no survivors, resolved means one possible forecast "
            "(even across multiple models). Otherwise pick the cheapest nonadaptive subset "
            "of probes distinguishing every pair of survivors with differing forecasts. "
            "Probe k separates a pair iff their predicted signals differ by MORE than twice "
            "the listed error (closed measurement intervals). Minimize total cost, then count, "
            "then lexicographic order of sorted probe IDs. Status measurable means such a plan "
            "exists, ambiguous means none exists. Use measure=[] when resolved and null for "
            "contradiction or ambiguous.",
            "schema": {
                "models": "sorted IDs",
                "year20": "sorted unique integers",
                "status": ["contradiction", "resolved", "measurable", "ambiguous"],
                "measure": "sorted probe IDs or null",
            },
        },
    )


_FEATURES = (
    "number of connected components",
    "total foreground pixel count",
    "largest connected component area",
    "number of singleton components",
    "number of components of area at least 3",
    "total 4-edge perimeter, including edges on the frame boundary",
    "number of distinct rows containing foreground pixels",
    "sum of squared component areas",
    "area occupied by components touching the frame boundary",
    "width in pixels of the bounding box of all foreground pixels",
)


def _feature(pixels, profile):
    if not pixels:
        return 0
    remaining = set(pixels)
    areas, boundary, perimeter = [], 0, 0
    while remaining:
        todo = [remaining.pop()]
        area = 0
        border = False
        while todo:
            i, j = todo.pop()
            border |= i in {0, 11} or j in {0, 11}
            area += 1
            for p in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
                if p not in pixels:
                    perimeter += 1
                if p in remaining:
                    todo.append(p)
                    remaining.remove(p)
        areas.append(area)
        if border:
            boundary += area
    return (
        len(areas),
        len(pixels),
        max(areas),
        areas.count(1),
        sum(a >= 3 for a in areas),
        perimeter,
        len({i for i, j in pixels}),
        sum(a * a for a in areas),
        boundary,
        max(j for i, j in pixels) - min(j for i, j in pixels) + 1,
    )[profile]


def _record(rng, profile, level, shifted):
    # Generate directly in observed pixel space. A stripe is an acquisition fault.
    cutoff = rng.randint(4, 7)
    raw = [[rng.randrange(cutoff) for _ in range(12)] for _ in range(12)]
    for _ in range(rng.randint(5, 14) + 4 * shifted):
        i, j = rng.randrange(12), rng.randrange(12)
        for _ in range(rng.randint(1, 6)):
            raw[i][j] = rng.randint(cutoff, 9)
            di, dj = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
            i, j = (i + di) % 12, (j + dj) % 12
    scar = rng.randrange(12)
    raw[scar] = [9] * 12
    pixels = {(i, j) for i, row in enumerate(raw) for j, v in enumerate(row) if i != scar and v >= cutoff}
    image = _feature(pixels, profile)
    times = sorted(rng.sample(range(18), 7 + level))
    excluded = rng.choice(times)
    missing = rng.choice([x for x in times if x != excluded])
    direction = rng.choice((-1, 1))
    trend = rng.uniform(-3, 3) + shifted * 2
    values = [
        None if t == missing else round(50 + t * trend + rng.gauss(0, 2) + (50 if t == excluded else 0), 2)
        for t in times
    ]
    good = [(t, v) for t, v in zip(times, values) if v is not None and t != excluded]
    center = mean(t for t, v in good)
    slope = direction * fsum((t - center) * v for t, v in good) / fsum((t - center) ** 2 for t, v in good)
    burden = rng.randint(-4, 5)
    obs = {
        "frame": ["".join(map(str, row)) for row in raw],
        "months": times,
        "readings": values,
        "note": f"Exclude frame row {scar}. Cutoff {cutoff}. Discard month {excluded}. "
        f"Readout polarity {direction:+d}. Prior burden {burden:+d}.",
    }
    features = [1, image, slope, burden, image * slope, burden * slope][: 4 + level]
    return obs, features


def _full_rank(rows):
    """Discard accidental designs with non-unique linear forecasts."""
    a = [list(row) for row in rows]
    for col in range(len(a[0])):
        pivot = max(range(col, len(a)), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) < 1e-7:
            return False
        a[col], a[pivot] = a[pivot], a[col]
        for i in range(col + 1, len(a)):
            scale = a[i][col] / a[col][col]
            a[i] = [x - scale * y for x, y in zip(a[i], a[col])]
    return True


def _multimodal(rng, profile, level):
    coeff = [rng.choice([-1, 1]) * rng.randint(2, 15) / 10 for _ in range(4 + level)]
    terms = ["1", "image", "slope", "burden", "image*slope", "burden*slope"][: len(coeff)]
    while True:
        train = [_record(rng, profile, level, False) for _ in range(10 + level)]
        if _full_rank([features for _, features in train]):
            break

    def forecast(vec):
        return fsum(a * b for a, b in zip(coeff, vec))

    data = [dict(obs, year20=forecast(vec)) for obs, vec in train]
    cases = []
    for _ in range(4 + level):
        obs, vec = _record(rng, profile, level, True)
        cases.append(
            (
                obs,
                {"image": vec[1], "slope": vec[2], "year20": forecast(vec)},
                {"image": 0, "slope": 0.0, "year20": mean(t["year20"] for t in data)},
            )
        )
    return _pack(
        "multimodal",
        cases,
        {
            "prompt": "Infer synthetic year-20 burden from an imaging, time-series and notes cohort. "
            "Each frame is a 12x12 grayscale raster of decimal digits. Use zero-based indices. "
            "Foreground means intensity >= note cutoff. Force the excluded row to background "
            "without deleting it. Use four-neighbor connectivity, no wraparound. Image feature: "
            + _FEATURES[profile]
            + ". Use 0 for an empty mask. Slope is OLS with intercept of "
            "readings on month, omitting nulls and the discarded month, multiplied by note "
            "polarity. Burden is the signed prior in the note. Fit ordinary least squares on "
            "training only using the ordered terms shown, including the constant. For each "
            "case in the shifted cohort report image feature, slope, and model prediction.",
            "training": data,
            "terms": terms,
            "schema": {"image": "integer", "slope": "float", "year20": "float"},
        },
    )


def _pack(suite, cases, details):
    inputs, reference, baseline = map(list, zip(*cases))
    public = {
        **details,
        "cases": inputs,
        "schema": {"results": [details["schema"]]},
        "prompt": details["prompt"] + " Return a results list in case order with exactly "
        "one record per case. Use exact discrete fields and absolute error <=1e-6 "
        "for each float. All records are simulated and for research evaluation only.",
    }
    return public, {"suite": suite, "reference": {"results": reference}, "baseline": {"results": baseline}}


def make(suite: str, index: int, seed: int) -> tuple[Record, Record]:
    if suite not in SUITES or type(index) is not int or not 0 <= index < 30:
        raise ValueError("Invalid evidence suite or index")
    factory = {
        "causal": _causal,
        "replication": _replication,
        "unknowns": _unknowns,
        "multimodal": _multimodal,
    }[suite]
    return factory(Random(f"{suite}:{index}:{seed}"), index % 10, index // 10)


def _numeric(x):
    # Do not let True, infinity, strings or enormous ints behave as predictions.
    return type(x) in (float, int) and abs(x) <= 1e100 and isfinite(x)


def _sorted_unique(x, kind, universe):
    return (
        type(x) is list
        and len(x) <= len(universe)
        and all(type(v) is kind and v in universe for v in x)
        and sorted(set(x)) == x
    )


def _valid(suite, case, item):
    if suite == "causal":
        adjust = item["adjust"]
        universe = set(case["observed_covariance"]) - {case["exposure"], case["outcome"]}
        return _numeric(item["crude"]) and (
            (adjust is None and item["effect"] is None)
            or (_sorted_unique(adjust, str, universe) and _numeric(item["effect"]))
        )
    if suite == "replication":
        return (
            item["pipeline"] in _AUDITS
            and type(item["replicates"]) is bool
            and all(_numeric(item[k]) for k in ("estimate", "repeat", "p", "repeat_p"))
            and 0 <= item["p"] <= 1
            and 0 <= item["repeat_p"] <= 1
        )
    if suite == "unknowns":
        return (
            _sorted_unique(item["models"], str, case["models"])
            and _sorted_unique(item["year20"], int, {v["year20"] for v in case["models"].values()})
            and item["status"] in ("resolved", "contradiction", "measurable", "ambiguous")
            and (item["measure"] is None or _sorted_unique(item["measure"], str, case["probes"]))
        )
    return (
        type(item["image"]) is int
        and 0 <= item["image"] <= 144**2
        and _numeric(item["slope"])
        and _numeric(item["year20"])
    )


def evaluate(public: Record, private: Record, answer: Record) -> dict[str, float]:
    """Score only well-formed submissions. Partial credit is case- and skill-specific."""
    suite = private["suite"]
    expected = private["reference"]["results"]
    if (
        not isinstance(answer, dict)
        or set(answer) != {"results"}
        or type(answer["results"]) is not list
        or len(answer["results"]) != len(expected)
    ):
        raise ValueError("Provide one result per evidence case")
    names = {
        "causal": ("causality", "prediction"),
        "replication": ("discovery", "generalization"),
        "unknowns": ("discovery", "planning"),
        "multimodal": ("prediction", "generalization"),
    }
    scores = []
    for case, gold, got in zip(public["cases"], expected, answer["results"], strict=True):
        if not isinstance(got, dict) or set(got) != set(gold) or not _valid(suite, case, got):
            raise ValueError("Invalid evidence record")
        ok = {
            k: (got[k] is not None and abs(got[k] - v) <= 1e-6 if type(v) is float else got[k] == v)
            for k, v in gold.items()
        }
        if suite == "causal":
            scores.append((ok["adjust"], 0.25 * ok["crude"] + 0.75 * ok["effect"]))
        elif suite == "replication":
            scores.append(
                (
                    mean([ok["pipeline"], ok["estimate"], ok["p"]]),
                    mean([ok["repeat"], ok["repeat_p"], ok["replicates"]]),
                )
            )
        elif suite == "unknowns":
            scores.append((ok["models"] and ok["year20"], ok["status"] and ok["measure"]))
        else:
            scores.append(((ok["image"] + ok["slope"]) / 2, ok["year20"]))
    return {name: float(mean(axis)) for name, axis in zip(names[suite], zip(*scores))}
