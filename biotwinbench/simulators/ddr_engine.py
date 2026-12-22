"""Dimensionless synthetic DNA damage response experiments for DDRBench.

Protocols specify kinetic parameters, not biological estimates. Each run
returns noisy assay rows and noise-free held-out population summaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, expm1, isfinite
from random import Random


@dataclass(frozen=True)
class DDRProtocol:
    name: str
    parameters: tuple[float, ...]


def _sigmoid(x):
    return 1 / (1 + exp(-x))


def _repair(p, phase, brca, ko, wrn, blm, time):
    resect, join, strand = p
    inputs = (resect, join, strand, phase, brca, ko, wrn, blm, time)
    if any(not isfinite(x) or x < 0 for x in inputs):
        raise ValueError("Repair inputs must be finite and non-negative")
    shield = (1 - ko) * (1 + 2 * brca)
    cut = resect * (0.12 + 0.88 * phase) * (1 - 0.42 * wrn) * (1 - 0.26 * brca) / (1 + shield)
    ligate = join * (0.35 + shield)
    hazard = cut + ligate
    if not isfinite(hazard) or hazard <= 0:
        raise ValueError("Total repair hazard must be finite and positive")
    ends = exp(-hazard * time)
    fraction = cut / hazard
    rates = (
        strand * (0.08 + 0.92 * phase) * (1 - 0.5 * brca) * (1 - 0.58 * blm),
        0.42 + 0.35 * wrn,
        0.18 + 0.36 * blm,
    )
    hr, alt, ssa = (fraction * x / sum(rates) for x in rates)
    assays = (
        ends + 0.25 * fraction * (1 - ends),
        hr * (1 - ends),
        alt * (1 - ends),
        shield * ends + 0.15 * (1 - fraction),
    )
    return assays, (1 - fraction, hr, alt, ssa)


def _dsb(p, rng):
    rows = []
    for phase, genotype, time in product((0, 1), range(5), (0.18, 0.45, 0.9, 1.8, 4)):
        x = (phase, *(int(genotype == i) for i in range(1, 5)), time)
        rows.append((x, _repair(p, *x)[0]))
    rescue = _repair(p, 1, 1, 1, 0, 0, 4)[1]
    single = _repair(p, 1, 1, 0, 0, 0, 4)[1]
    return rows, {
        "c_nhej": rescue[0],
        "hr": rescue[1],
        "alt_mmej": rescue[2],
        "ssa": rescue[3],
        "hr_rescue_fold": rescue[1] / single[1],
    }


def _fork(p, deficient, parpi, atri, weei):
    collapse, checkpoint, cliff = p
    inputs = (collapse, checkpoint, cliff, deficient, parpi, atri, weei)
    if any(not isfinite(x) or x < 0 for x in inputs):
        raise ValueError("Fork inputs must be finite and non-negative")
    trapped = parpi / (0.43 + parpi)
    damage = collapse * (0.22 + trapped) * (1 + 0.76 * deficient)
    chk = _sigmoid(6 * (damage - checkpoint)) / (1 + 3 * atri)
    broken = damage * (1 - 0.65 * chk) * (1 + 0.5 * atri)
    mitotic = broken * (1 + 0.9 * weei)
    catastrophe = _sigmoid(9 * (mitotic - cliff))
    survival = exp(-0.36 * broken) * (1 - 0.94 * catastrophe)
    return (
        (trapped * (1 + broken), chk + 0.1 * trapped, 1 - exp(-broken), catastrophe + 0.12 * broken),
        survival,
        mitotic,
    )


def _checkpoint(p, rng):
    rows = []
    for deficient, drug, dose in product((0, 1), range(3), range(1, 18)):
        x = (deficient, *(dose / 10 if i == drug else 0 for i in range(3)))
        rows.append((x, _fork(p, *x)[0]))
    wt, mutant = (_fork(p, d, 0.6, 0.45, 0)[1] for d in (0, 1))
    mono = [_fork(p, 1, a, b, 0)[1] for a, b in ((0.6, 0), (0, 0.45), (0, 0))]
    threshold = next((i / 100 for i in range(201) if _fork(p, 1, i / 100, 0.45, 0)[2] >= p[2]), 2.01)
    return rows, {
        "wt_survival": wt,
        "brca2_survival": mutant,
        "therapeutic_index": wt / mutant,
        "bliss_excess": mono[0] * mono[1] / mono[2] - mutant,
        "irreversible_dose": threshold,
    }


def _recq(p, wrn, blm, stabilizer, load):
    unwind, dissolve, lag = p
    stalled = load * (0.25 + stabilizer) / (1 + unwind * (1 - wrn) + 0.4 * (1 - blm))
    fibers = 1 / (1 + stalled + 0.14 * blm)
    exchange = (1 + stalled) / (1 + dissolve * (1 - blm))
    loss = -expm1(-lag * (0.16 + stalled) * (1 + 2 * wrn))
    aging = 2 * loss + 0.4 * exchange + 1 - fibers
    return (fibers, exchange, stalled / (1 + stalled), loss), aging


def _helicase(p, rng):
    rows = []
    for (w, b, g), load in product(
        ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0.6), (0, 0, 1), (0, 1, 0.6)), range(1, 11)
    ):
        x = (w, b, g, load / 5)
        rows.append((x, _recq(p, *x)[0]))
    assays, aging = _recq(p, 1, 0, 1, 2.4)
    # Compare three partial rescue interventions at equal nominal intensity.
    rescues = [_recq(p, w, 0, g, 2.4)[1] for w, g in ((0.5, 1), (1, 0.5))]
    rescues.append(aging - assays[3])
    return rows, {
        "fiber_speed": assays[0],
        "sce": assays[1],
        "telomere_loss": assays[3],
        "aging_fold": aging / _recq(p, 0, 0, 0, 2.4)[1],
        "bottleneck": 1 + rescues.index(min(rescues)),
        "best_gain": aging - min(rescues),
    }


def _biopsy(p, cin, trex, t, rng, size):
    hazard, clearance, shape = p
    ruptured = -expm1(-hazard * cin * t)
    decay = exp(-clearance * trex * t)
    # Conditional Monte Carlo integrates over rupture status exactly.
    dna = sting = clones = shattered = 0.0
    for _ in range(size):
        shards = rng.paretovariate(shape) * cin
        exposed = shards * decay
        activation = exposed**3 / (8 + exposed**3)
        shattered += shards > 4
        dna += exposed / (1 + exposed)
        sting += activation
        clones += exp(-0.13 * shards) * (1 - 0.8 * activation)
    return (
        ruptured,
        ruptured * shattered / size,
        ruptured * dna / size,
        ruptured * sting / size,
        1 - ruptured + ruptured * clones / size,
    )


def _micronuclei(p, rng):
    rows = []
    for x in product((0.4, 0.9, 1.35, 1.8), (0.45, 1.0), (0.4, 1.0, 2.0, 3.0)):
        r, s, d, a, c = _biopsy(p, *x, rng, 8192)
        rows.append((x, (r + 0.15 * d, s + 0.12 * r, d + 0.1 * a, a + 0.04 * s, c - 0.1 * s)))
    r, s, d, a, c = _biopsy(p, 3.0, 0, 3.0, rng, 160000)
    intact = _biopsy(p, 3.0, 1.0, 3.0, rng, 160000)
    return rows, {
        "ruptured": r,
        "chromothripsis": s,
        "inflammation": a,
        "clonal_survival": c,
        "inflammation_gain": a - intact[3],
        "survival_cost": intact[4] - c,
    }


def _regimen(p, parp, atr, sen, nad):
    kill, injury, repair = p
    pressure = parp + atr + 0.95 * parp * atr
    clearance = -expm1(-kill * pressure - 0.55 * sen)
    marrow = exp(-injury * (pressure + 0.6 * sen**2) / (1 + 0.75 * nad))
    residual = -expm1(-0.22 * (0.4 + pressure) / (1 + repair * nad))
    weights = (1 + parp, 1.2 * (1 + nad) / (1 + atr), 0.3 + 0.6 * atr)
    nhej, hr, alt = ((1 - residual) * x / sum(weights) for x in weights)
    burden = parp + 1.2 * atr + 0.8 * sen + 0.65 * nad
    utility = clearance + 0.32 * (1 - exp(-3 * sen)) + 0.35 * hr - 0.14 * burden - 0.42 * residual
    return {
        "burden": burden,
        "marrow_survival": marrow,
        "residual_unrepaired": residual,
        "c_nhej": nhej,
        "hr": hr,
        "alt_mmej": alt,
        "clearance": clearance,
        "utility": utility,
    }


def _pareto(p, rng):
    rows = []
    for x in product((0.0, 0.35, 0.8), repeat=4):
        if sum(v > 0 for v in x) > 2:
            continue
        d = _regimen(p, *x)
        rows.append(
            (
                x,
                (
                    d["clearance"] + 0.1 * d["hr"],
                    d["marrow_survival"] ** 2,
                    1.5 * d["residual_unrepaired"] + 0.2 * d["alt_mmej"],
                ),
            )
        )
    best = None
    for x in product([i / 10 for i in range(11)], repeat=4):
        d = _regimen(p, *x)
        if d["burden"] > 1.65 + 1e-12 or d["marrow_survival"] < 0.725 or d["residual_unrepaired"] > 0.13:
            continue
        if best is None or d["utility"] > best["utility"]:
            best = dict(u_parpi=x[0], u_atri=x[1], u_senolytic_ddr=x[2], u_nad_boost=x[3], **d)
    if best is None:
        raise ValueError("No feasible DDR regimen")
    return rows, best


_MODELS = {
    "dsb_pathway_choice_hr_nhej_mmej": (_dsb, (1.73, 0.56, 2.31)),
    "atm_atr_chk_parpi_synthetic_lethality": (_checkpoint, (1.24, 0.84, 1.14)),
    "wrn_blm_progeria_g4_replication_stress": (_helicase, (2.63, 3.42, 0.36)),
    "chromothripsis_micronucleus_cgas_sting": (_micronuclei, (0.53, 0.71, 1.78)),
    "ddr_cross_axis_pareto_checkpoint_vs_cancer": (_pareto, (1.71, 0.47, 1.35)),
}


def list_builtin_protocols() -> list[str]:
    return list(_MODELS)


def get_builtin_protocol(name: str) -> DDRProtocol:
    if name not in _MODELS:
        raise ValueError(f"Unknown DDR protocol {name!r}")
    return DDRProtocol(name, _MODELS[name][1])


def run_ddr_experiment(protocol: DDRProtocol | str, seed: int = 42) -> dict:
    """Use a protocol name or supply a modified parameter tuple in model order."""
    if isinstance(protocol, str):
        protocol = get_builtin_protocol(protocol)
    rng = Random(seed)
    rows, values = _MODELS[protocol.name][0](protocol.parameters, rng)
    measurements = [(*x, *(round(rng.gauss(v, 0.003 + 0.009 * abs(v)), 8) for v in y)) for x, y in rows]
    return {
        "protocol": protocol.name,
        "seed": seed,
        "observations": measurements,
        "values": values,
        "claim_scope": "synthetic-benchmark-data",
    }
