"""Deterministic, synthetic development models. No individual forecasts.

Time is advanced on integer observation ticks. Refinement subdivides a tick,
never the observation policy or the forcing schedule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from math import fsum
from random import Random
from typing import Any


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hill(x, k):
    return x * x / (x * x + k * k)


def advance(y, rhs, dt, subdivisions=1):
    """Classical vector RK4 with any forcing enclosed in rhs held fixed."""
    h = dt / subdivisions
    for _ in range(subdivisions):
        a = rhs(y)
        b = rhs([v + h * dv / 2 for v, dv in zip(y, a, strict=True)])
        c = rhs([v + h * dv / 2 for v, dv in zip(y, b, strict=True)])
        d = rhs([v + h * dv for v, dv in zip(y, c, strict=True)])
        y = [v + h / 6 * (i + 2 * j + 2 * k + l) for v, i, j, k, l in zip(y, a, b, c, d, strict=True)]
    return y


def route(markers, events):
    """Exchange current suffixes. Slots retain their centromere identities."""
    rows = [list(r) for r in markers]
    require(len(rows) == 4 and all(len(r) == 6 and set(r) <= {0, 1} for r in rows), "invalid tetrad")
    for cut, i, j in events:
        require(
            0 < cut < 6 and 0 <= i < 4 and 0 <= j < 4 and i // 2 != j // 2, "invalid nonsister exchange"
        )
        rows[i][cut:], rows[j][cut:] = rows[j][cut:], rows[i][cut:]
    return rows


def germline(initial, loss, rate):
    m, l, r = map(Fraction, (initial, loss, rate))
    require(all(0 <= v <= 1 for v in (m, l, r)), "invalid mark or probability")
    erased = written = Fraction(0)
    for _ in range(5):
        erased += l * m
        m *= 1 - l
    nadir = m
    for _ in range(4):
        inc = r * (1 - m)
        written += inc
        m += inc
    return nadir, m, erased, written


def marks(m, maintenance, oxidation):
    m, p, o = map(Fraction, (m, maintenance, oxidation))
    require(all(0 <= v <= 1 for v in (m, p, o)), "invalid modification rate")
    h = total = Fraction(0)
    for cycle in range(1, 6):
        b = o * m
        total += b
        m, h = (m - b) * (1 + p) / 2, (h + b) / 2
        yield cycle, (m, h, 1 - m - h, m + h, total)


def imprint(args):
    m = germline(*args[:3])[1]
    return float(dict(marks(m, *args[3:]))[5][0])


def expression(bit, mark, gain=0.6):
    capacity = 0.7 + gain * bit
    z = 0.05 + 0.95 * hill(mark, 0.5)
    return capacity * z, capacity * (1 - z)


def activation(drive, refinement=1):
    def rhs(y):
        E, C, A, *_ = y
        release = (0.02 + 3 * u) * E
        pump = 2 * A * C / (0.2 + C)
        regen = 0.8 * (1 - A) * (1 + hill(C, 0.3))
        use = 0.35 * pump + 0.1 * A
        return pump - release, release - pump, regen - use, hill(C, 0.35), regen, use

    y = [0.95, 0.05, 0.8, 0.0, 0.0, 0.0]
    for u in drive:
        require(u >= 0, "negative drive")
        y = advance(y, rhs, 1 / 128, refinement)
        require(min(y) >= 0 and y[2] <= 1, "invalid activation state")
        yield y


def polarity(cells, edges, refinement=1):
    """Return expected TE and ICM weights at local times 3 and 6."""
    adj = [set() for _ in cells]
    for i, j in edges:
        require(i != j and 0 <= i < len(adj) and 0 <= j < len(adj) and j not in adj[i], "invalid contact")
        adj[i].add(j)
        adj[j].add(i)
    adj = [sorted(a) for a in adj]
    require(cells and all(w > 0 and e >= 0 for e, w in cells), "invalid cell")

    def rhs(y):
        return [
            0.9 * e * (1 - y[i]) - (0.30 + 0.32 * fsum(y[j] for j in adj[i])) * y[i]
            for i, (e, _) in enumerate(cells)
        ]

    y = [0.1] * len(cells)
    result = {}
    for t in (3, 6):
        for _ in range(96):
            y = advance(y, rhs, 1 / 32, refinement)
        shares = [(w, hill(v, 0.45)) for v, (_, w) in zip(y, cells)]
        result[t] = (fsum(w * f for w, f in shares), fsum(w * (1 - f) for w, f in shares))
    return result


def villi(T, K, refinement=1):
    require(0 < T < K, "invalid initial trophoblast budget")

    def rhs(y):
        C, S, V, D, B = y
        b = 0.35 * C * (1 - (C + S + V) / K)
        require(b >= 0, "negative proliferation")
        s, v, d = 0.16 * C, 0.09 * C, 0.04 * S
        return b - s - v, s - d, v, d, b

    y = [T, 0.0, 0.0, 0.0, 0.0]
    result = {}
    for t in (5, 10):
        for _ in range(80):
            y = advance(y, rhs, 1 / 16, refinement)
        require(min(y) > 0, "nonpositive villous compartment")
        result[t] = y
    return result


def strip(sources, gain, refinement=1):
    """Four successive eight-unit windows. A, B, E then total production and loss."""
    n = len(sources[0])
    require(n >= 2 and gain >= 0, "invalid strip")

    def lap(x):
        padded = [x[0], *x, x[-1]]
        flux = [a - 2 * b + c for a, b, c in zip(padded, x, padded[2:])]
        require(abs(fsum(flux)) < 1e-11, "nonzero boundary flux")
        return flux

    def rhs(y):
        A, B = y[:n], y[n : 2 * n]
        p = [u + gain * hill(a, 0.35) / (1 + b) for a, b, u in zip(A, B, source, strict=True)]
        return (
            [0.25 * da + s - 0.45 * a for da, s, a in zip(lap(A), p, A)]
            + [1.4 * db + 0.35 * hill(a, 0.4) - 0.24 * b for db, a, b in zip(lap(B), A, B)]
            + A
            + [fsum(p), 0.45 * fsum(A)]
        )

    y = [0.0] * (3 * n + 2)
    for source in sources:
        for _ in range(256):
            y = advance(y, rhs, 1 / 32, refinement)
            require(min(y) >= 0, "negative field")
        yield y[:n], y[n : 2 * n], y[2 * n : 3 * n], y[-2], y[-1]


def growth(supply, refinement=1):
    """Whole-path continuation conditional on still being undelivered."""

    def rhs(y):
        u = 1.25 * y[0]
        c = 0.18 * u
        return J - u, (1 - v) * (u - c), v * (u - c), c, J

    days = {84: [4.0, 84.0, 6.0, 0.0, 0.0]}
    for d in range(84, 280):
        G, qm, qf, delta = supply[d]
        require(min(G, qm, qf, delta) > 0, "invalid supply")
        J = delta / (1 / G + 1 / qm + 1 / qf)
        v = 0.08 + 0.30 * ((d - 84) / 196) ** 2
        y = advance(days[d], rhs, 1, 8 * refinement)
        require(min(y) >= 0 and abs(fsum(y[:4]) - y[4] - 94) < 1e-8, "invalid allocation")
        days[d + 1] = y
    return days


def delivery(mass, lag, refinement=1):
    """Unconditional onset and completion CDFs with right censoring."""
    require(len(lag) == 3 and min(lag) >= 0 and abs(fsum(lag) - 1) < 1e-12, "invalid delay PMF")

    def rhs(y):
        a, b, c, _ = y
        return (
            0.10 * r + 0.04 * hill(M, 2700) - 0.13 * a,
            0.3 * hill(a, 0.62) * (1 - b) - 0.09 * b,
            (0.22 * hill(b, 0.55) + 0.07 * hill(c, 0.4)) * (1 - c) - 0.16 * c,
            0.003 + 0.25 * hill(c, 0.54) * hill(a, 0.65),
        )

    y = [0.08, 0.07, 0.04, 0.0]
    S = 1.0
    O, B, onset, birth = {}, {}, {}, {}
    for d in range(224, 280):
        r, M = (d - 224) / 56, mass[d]
        require(M > 0, "invalid daily mass")
        y = advance(y, rhs, 1, 8 * refinement)
        survival = math.exp(-y[3])
        y[3] = 0.0
        t = d + 1
        O[t] = S * (1 - survival)
        S *= survival
        B[t] = fsum(p * O.get(t - l, 0.0) for l, p in enumerate(lag, 1))
        onset[t], birth[t] = fsum(O.values()), fsum(B.values())
    labor = fsum(o * fsum(lag[280 - t :]) for t, o in O.items())
    require(onset[280] >= 0.5 and birth[280] >= 0.5, "missing unconditional median")
    return onset, birth, B, S, labor


def linked_arm(bits, imprints, sync, flows, lag, refinement=1, gain=0.6):
    I = fsum(expression(bit, m, gain)[0] for bit, m in zip(bits, imprints, strict=True))
    supply = {
        d: (sync / 10 * (0.55 + 0.45 * I) * (0.09 + 1.15 * ((d - 84) / 196) ** 2), *flows)
        for d in range(84, 280)
    }
    days = growth(supply, refinement)
    mass = {t: y[1] + y[2] for t, y in days.items()}
    onset, birth, B, S, labor = delivery(mass, lag, refinement)
    N = fsum(B[t] * mass[t] for t in B)
    return I, mass, onset, birth, S, labor, N


@dataclass
class DevelopmentProtocol:
    name: str
    module: str
    params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def _report(inflow, outflow, **observables):
    left, right = fsum(inflow.values()), fsum(outflow.values())
    require(left > 0 and math.isclose(left, right, rel_tol=1e-8), "development budget failed")
    require(
        all(
            math.isfinite(v) and v >= 0
            for v in (*inflow.values(), *outflow.values(), *observables.values())
        ),
        "invalid model state",
    )
    return {"inputs": inflow, "outputs": outflow, **observables}


def simulate_meiotic_inheritance(rng, initial, loss, write):
    rows = route([[i // 2] * 6 for i in range(4)], [(2, 0, 3), (4, 1, 2)])
    selected = rng.randrange(4)
    _, final, erased, written = germline(*map(str, (initial, loss, write)))
    I, _ = expression(rows[selected][4], float(final))
    return _report(
        {"incoming": initial, "written": float(written)},
        {"retained": float(final), "erased": float(erased)},
        linked_expression=I,
    )


def simulate_zygote_to_morula(rng, drive, maintenance):
    *_, atp, signal, regen, use = list(activation(drive if t % 113 < 51 else 0.0 for t in range(512)))[-1]
    require(signal >= 0.4, "activation absent")
    retained = dict(marks("0.763", str(maintenance), "0.019"))[5][0]
    # Initial energy plus regeneration accounts for final ATP and use.
    return _report(
        {"available": regen + 0.8},
        {"atp": atp, "use": use},
        signal_integral=signal,
        retained_mark=float(retained),
    )


def _placenta(rng, capacity):
    cells = [(rng.uniform(0.16, 1.07), rng.uniform(0.82, 1.18)) for _ in range(17)]
    T, _ = polarity(cells, [(i, (i + 1) % 17) for i in range(17)])[6]
    return T, villi(T, capacity)[10]


def simulate_blastocyst_to_villi(rng, capacity):
    T, (C, S, V, D, B) = _placenta(rng, capacity)
    return _report(
        {"incoming": T, "production": B},
        {"cycling": C, "syncytium": S, "invasive": V, "shed": D},
        area=S / 10,
    )


def simulate_axis_to_organs(rng, source, gain):
    require(source > 0, "nonpositive source")

    def run(g):
        return list(strip([[source] * 2 + [0.0] * 30] * 4, g))[-1]

    A, _, E, P, D = run(gain)
    passive = run(0.0)[2]
    return _report(
        {"production": P},
        {"field": fsum(A), "loss": D},
        relay_ingress=fsum(hill(e, 2) for e in E),
        passive_ingress=fsum(hill(e, 2) for e in passive),
    )


def simulate_fetoplacental_balance(rng, scale, qm, qf, delta):
    supply = {d: (scale * (0.09 + 1.15 * ((d - 84) / 196) ** 2), qm, qf, delta) for d in range(84, 280)}
    days = growth(supply)
    X, L, F, W, A = days[280]
    return _report(
        {"net_available": A + 94},
        {"free": X, "structure": L, "reserve": F, "spent": W},
        mid_mass=fsum(days[210][1:3]),
    )


def simulate_inheritance_to_birth(rng, capacity, qm, qf, delta, *, trace=None):
    T, (_, S, *_) = _placenta(rng, capacity)
    marks = [
        imprint(row)
        for row in [(".67", ".44", ".023", ".91", ".03"), (".12", ".54", ".62", ".95", ".014")]
    ]
    out = {}
    chromosomes = [[i // 2] * 6 for i in range(4)]
    maternal = route(chromosomes, [(2, 0, 3), (4, 0, 3)])[0][4]
    paternal = route(chromosomes, [(1, 1, 2), (5, 0, 2)])[1][4]
    for label, bits in (("original", [maternal, paternal]), ("reciprocal", [paternal, maternal])):
        I, mass, onset, birth, free, labor, N = linked_arm(
            bits, marks, S, (qm, qf, delta), (0.22, 0.53, 0.25)
        )
        if trace is not None:
            trace[label] = {
                "marker_pair": bits, "marks": marks, "trophoblast": T, "syncytium": S,
                "daily": [{"day_pf": d, "mass_equivalent": m,
                           "onset_cdf": onset.get(d, 0.0), "delivered_cdf": birth.get(d, 0.0)}
                          for d, m in mass.items()],
            }
        # Resolve each probability mass into the three terminal states.
        out[label] = _report(
            {"onset": 1 - free},
            {"in_labor": labor, "delivered": birth[280]},
            imprinted_output=I,
            mean_mass=N / birth[280],
            late_mass=mass[266],
            onset_free=free,
        )
    return out


_PROTOCOLS = {
    "meiotic_inheritance": (
        simulate_meiotic_inheritance,
        dict(initial=0.831, loss=0.47, write=0.351),
        "Germline marks and routed cis output. The seed selects a chromatid.",
    ),
    "zygote_to_morula": (
        simulate_zygote_to_morula,
        dict(drive=1.137, maintenance=0.927),
        "Activation energy and mark retention. Fixed pulses and rates make the result independent of the seed.",
    ),
    "blastocyst_to_villi": (
        simulate_blastocyst_to_villi,
        dict(capacity=53.73),
        "Position and trophoblast budget. The seed sets cell exposures and weights.",
    ),
    "axis_to_organs": (
        simulate_axis_to_organs,
        dict(source=0.547, gain=1.176),
        "Relay and passive ingress. Fixed sources and coupling make the result independent of the seed.",
    ),
    "fetoplacental_balance": (
        simulate_fetoplacental_balance,
        dict(scale=1.117, qm=1.33, qf=1.19, delta=77.7),
        "Exchange and growth. A fixed daily supply schedule makes the result independent of the seed.",
    ),
    "inheritance_to_birth": (
        simulate_inheritance_to_birth,
        dict(capacity=49.53, qm=1.47, qf=1.24, delta=78.9),
        "Matched reciprocal conceptions. Both arms share cell exposures and weights drawn with the seed.",
    ),
}


def list_builtin_protocols() -> list[str]:
    return list(_PROTOCOLS)


def get_builtin_protocol(name: str) -> DevelopmentProtocol:
    _, params, notes = _PROTOCOLS[name]
    return DevelopmentProtocol(name, name, params.copy(), notes)


def run_development_experiment(protocol: DevelopmentProtocol | str, seed: int = 42) -> dict[str, Any]:
    if isinstance(protocol, str):
        protocol = get_builtin_protocol(protocol)
    require(protocol.module in _PROTOCOLS, f"Unknown protocol module {protocol.module!r}")
    simulate, defaults, _ = _PROTOCOLS[protocol.module]
    require(
        protocol.params.keys() == defaults.keys()
        and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in protocol.params.values()),
        "invalid protocol parameters",
    )
    result = simulate(Random(seed), **protocol.params)
    return {"protocol": protocol.name, "module": protocol.module, "seed": seed, "result": result}
