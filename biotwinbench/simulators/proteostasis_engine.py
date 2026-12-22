"""Synthetic dimensionless proteostasis assays and counterfactuals.

Only noisy downstream measurements enter the assay table. Forecasts are
computed separately from the same kinetics without measurement error.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, isfinite
from random import Random


@dataclass(frozen=True)
class ProteostasisProtocol:
    name: str
    parameters: tuple[float, ...]


def _flux(p, load, hsp, inhibition, cma, age):
    vmax, km, feedback = p
    inputs = (vmax, km, feedback, load, hsp, inhibition, cma, age)
    if any(not isfinite(x) or x < 0 for x in inputs):
        raise ValueError("Flux inputs must be finite and non-negative")
    folded = 1.65 * hsp * load / (1.8 + load + age)
    pool = load - folded
    ups = min(pool, vmax * pool / (km + pool) * (1 - inhibition) / (1 + feedback * pool**2 + 0.6 * age))
    remainder = pool - ups
    auto = remainder * cma / (1 + cma + age + 0.2 * remainder)
    sink = remainder - auto
    return (folded + 0.18 * auto, pool / (0.4 + ups), ups + 0.6 * auto, sink / (1 + sink)), (
        folded,
        ups,
        auto,
        sink,
    )


def _pulse(p):
    rows = []
    for x in product((0.5, 1.2, 2.4, 3.8), (0.55, 1.0), (0.0, 0.48), (0.4, 1.0), (0.0, 0.3)):
        rows.append((x, _flux(p, *x)[0]))
    forecast = _flux(p, 6.4, 0.7, 0.32, 0.65, 1)[1]
    return rows, {
        "nascent_misfold_load": 6.4,
        "folding_flux": forecast[0],
        "ups_degradation_flux": forecast[1],
        "autophagy_flux": forecast[2],
        "aggregation_sink": forecast[3],
    }


def _fibrils(p, total, seed, primary=1.0, secondary=1.0):
    """Euler integration for polymer mass, fibril number and transient oligomers."""
    kn, elongation, k2, frag = p
    mass, number, oligomer = seed, seed / 12, 0.0
    trace = []
    for step in range(1201):
        trace.append((mass, number, oligomer))
        free = total - mass
        births = (kn * primary + k2 * secondary * mass) * free**2
        growth = 2 * elongation * free * number
        number += 0.05 * (births + frag * mass)
        mass = min(total, mass + 0.05 * growth)
        oligomer += 0.05 * (births - 0.8 * oligomer)
    return trace


def _amyloid(p):
    rows = []
    for total, seed in product((0.7, 1.0, 1.45, 1.85), (0.0, 0.02, 0.12)):
        trace = _fibrils(p, total, seed)
        for step in range(40, 1201, 40):
            mass, number, oligomer = trace[step]
            rows.append(
                ((total, seed, step * 0.05), (mass / (0.3 + mass), 35 * oligomer + 0.035 * number))
            )
    forecast = {}
    for key, a, b in (("control", 1, 1), ("dnajb6", 0.08, 1), ("hsp70", 1, 0.08)):
        trace = _fibrils(p, 2.25, 0.0, a, b)
        forecast[key + "_lag"] = next((i * 0.05 for i, row in enumerate(trace) if row[0] >= 0.225), 60.05)
        forecast[key + "_peak"] = max(row[2] for row in trace)
    return rows, forecast


def _stress(p, load, isrib, ramp):
    midpoint, threshold, gain = p
    phospho = atf4 = gadd34 = chop = 0.0
    trace = []
    for t in range(1, 81):
        stress = load * min(t / 32, 1) if ramp else load
        perk = stress**2 / (midpoint**2 + stress**2)
        phospho += 0.24 * (perk / (1 + gadd34) - phospho)
        brake = phospho * (1 - 0.92 * isrib)
        atf4 += 0.18 * (brake - atf4)
        gadd34 += 0.1 * (1.2 * atf4 - gadd34)
        translation = 1 - 0.9 * brake
        drive = stress * translation + 0.48 * atf4 + gain * chop
        chop += 0.16 * (1 / (1 + exp(-9 * (drive - threshold))) - chop)
        trace.append((phospho, atf4, gadd34, chop, translation))
    return trace


def _isr(p):
    rows = []
    for load, u in product((0.48, 0.72, 0.91, 1.2, 1.5, 1.68, 1.75, 1.8), (0.0, 0.22)):
        for t, (ph, a, g, c, tr) in enumerate(_stress(p, load, u, True), 1):
            if t % 4 == 0:
                rows.append(((load, u, t), (ph + 0.12 * g, a + 0.16 * ph, g + 0.25 * c, c + 0.06 * a)))
    window = []
    for i in range(101):
        *_, c, tr = _stress(p, 1.42, i / 100, False)[-1]
        if tr >= 0.68 and c < 0.5:
            window.append(i / 100)
    if not window:
        raise ValueError("Empty chronic ISR rescue window")
    tipping = next(
        (i / 100 for i in range(100, 251) if _stress(p, i / 100, 0, False)[-1][3] >= 0.5), 2.51
    )
    low, high = (_stress(p, 1.6, u, False)[-1][3] for u in (0.0, 1.0))
    return rows, {
        "window_start": min(window),
        "window_end": max(window),
        "untreated_tipping_load": tipping,
        "extreme_chop_low": low,
        "extreme_chop_high": high,
        "excess_chop": high - low,
    }


def _rqc(p, age, pause, znf, ltn, nemf):
    collision, vmax, km = p
    stress = (age - 20) / 60
    hits = collision * pause * exp(1.35 * stress)
    tagged = hits * znf / (0.4 + znf)
    cleared = min(tagged, vmax * ltn * tagged / (km + tagged) / (1 + 0.65 * stress))
    tails = (tagged - cleared) * nemf
    clog = tails**2 + 0.25 * (hits - tagged)
    imported = 1 / (1 + clog)
    return (hits / (1 + hits), tails + 0.14 * tagged, imported + 0.05 * cleared), (
        hits,
        cleared,
        tails,
        imported,
    )


def _ribosome(p):
    rows = []
    for age, pause, factors in product(
        range(20, 61, 5), (0.75, 1.35), ((1, 1, 1), (0.5, 1, 1), (1, 0.5, 1), (1, 1, 0.5))
    ):
        x = (age, pause, *factors)
        rows.append((x, _rqc(p, *x)[0]))
    ages = []
    for ltn in (1.0, 1.6):
        ages.append(next((a for a in range(20, 111) if _rqc(p, a, 1, 1, ltn, 1)[1][-1] < 0.5), 111))
    hits, cleared, tails, imported = _rqc(p, 85, 1, 1, 1, 1)[1]
    return rows, {
        "collapse_age": ages[0],
        "rescued_age": ages[1],
        "age85_collisions": hits,
        "age85_clearance": cleared,
        "age85_cat": tails,
        "age85_import": imported,
    }


def _regimen(p, ups, auto, hsp, isrib):
    capacity, synergy, penalty = p
    translation = 0.81 + 0.22 * isrib - penalty * (auto**2 + 0.6 * ups**2) - 0.09 * hsp
    weights = (
        capacity * (1 + 2 * ups),
        0.8 + 1.8 * auto,
        1 + 1.5 * hsp + synergy * auto * hsp,
        2.3 * translation**2 / (1 + 2.4 * ups + 0.8 * hsp),
    )
    u, a, f, g = (x / sum(weights) for x in weights)
    burden = ups + 0.9 * auto + 1.15 * hsp + 0.7 * isrib
    utility = f + 0.35 * u + 0.65 * translation + 0.4 * a - 0.95 * g - 0.08 * burden
    return {
        "burden": burden,
        "translation_rate": translation,
        "ups_share": u,
        "autophagy_share": a,
        "folding_share": f,
        "aggregate_share": g,
        "utility": utility,
    }


def _pareto(p):
    rows = []
    for x in product((0.0, 0.4, 0.9), repeat=4):
        if sum(v > 0 for v in x) > 2:
            continue
        d = _regimen(p, *x)
        rows.append(
            (
                x,
                (
                    d["translation_rate"] + 0.15 * d["folding_share"],
                    d["aggregate_share"] + 0.25 * d["autophagy_share"],
                    d["ups_share"] / (0.2 + d["folding_share"]),
                ),
            )
        )
    best = None
    for x in product([i / 10 for i in range(11)], repeat=4):
        d = _regimen(p, *x)
        if d["burden"] > 1.85 + 1e-12 or d["translation_rate"] < 0.79:
            continue
        if best is None or d["utility"] > best["utility"]:
            best = dict(
                u_ups_activator=x[0], u_autophagy_inducer=x[1], u_hsp70_coinducer=x[2], u_isrib=x[3], **d
            )
    if best is None:
        raise ValueError("No feasible proteostasis regimen")
    return rows, best


_MODELS = {
    "chaperone_ups_autophagy_flux_conservation": (_pulse, (2.38, 1.16, 0.112)),
    "amyloid_tau_nucleation_fragmentation_seeding": (_amyloid, (0.00042, 0.72, 0.026, 0.0036)),
    "isr_perk_eif2a_atf4_bistable_switch": (_isr, (0.82, 1.58, 0.64)),
    "ribosome_pausing_rqc_aging_collapsing_network": (_ribosome, (0.68, 1.85, 0.87)),
    "proteostasis_pareto_ups_autophagy_isrib": (_pareto, (1.17, 1.82, 0.19)),
}


def list_builtin_protocols() -> list[str]:
    return list(_MODELS)


def get_builtin_protocol(name: str) -> ProteostasisProtocol:
    if name not in _MODELS:
        raise ValueError(f"Unknown proteostasis protocol {name!r}")
    return ProteostasisProtocol(name, _MODELS[name][1])


def run_proteostasis_experiment(protocol: ProteostasisProtocol | str, seed: int = 42) -> dict:
    """Use a protocol name or supply a modified parameter tuple in model order."""
    if isinstance(protocol, str):
        protocol = get_builtin_protocol(protocol)
    rows, values = _MODELS[protocol.name][0](protocol.parameters)
    rng = Random(seed)
    measurements = [(*x, *(round(rng.gauss(v, 0.003 + 0.009 * abs(v)), 8) for v in y)) for x, y in rows]
    return {
        "protocol": protocol.name,
        "seed": seed,
        "observations": measurements,
        "values": values,
        "claim_scope": "synthetic-benchmark-data",
    }
