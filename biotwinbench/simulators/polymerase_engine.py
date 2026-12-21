"""Synthetic polymerase perturbation lab, using only the Python standard library.

These dimensioned toy models specify benchmark hypotheses, not fitted human
kinetics, clinical dose responses or validated longevity predictions. In
particular both the idling cliff and deletion speed advantage are assumptions.
Time units are seconds (single encounter), days (redox), or years (organism).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def _check(*values, positive=False):
    if any(not math.isfinite(v) or v < 0 or (positive and v == 0) for v in values):
        raise ValueError("Expected finite " + ("positive" if positive else "nonnegative") + " values")


def _fraction(*values):
    _check(*values)
    if any(v > 1 for v in values):
        raise ValueError("Fraction outside [0, 1]")


def _product(a, b):
    cols = tuple(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def _propagate(edges, seconds):
    """First row of exp(Qt) by scaled uniformization and squaring.

    The scaled Poisson mean is at most one. At 20 terms the remaining
    probability is below double precision. Renormalize stochastic rows to
    prevent roundoff being amplified in long incubations.
    """
    rate = max(sum(row.values()) for row in edges)
    power = max(0, math.ceil(math.log2(max(1.0, rate * seconds))))
    mu = rate * seconds / 2**power
    jump = [[row.get(j, 0.0) / rate for j in range(7)] for row in edges]
    for i, row in enumerate(jump):
        row[i] = 1 - sum(row)
    # Horner evaluation of the truncated Poisson series.
    eye = [[float(i == j) for j in range(7)] for i in range(7)]
    matrix = eye
    for n in range(20, 0, -1):
        matrix = [
            [e + x * mu / n for e, x in zip(row, prod)]
            for row, prod in zip(eye, _product(matrix, jump))
        ]
    for i in range(power + 1):
        if i:
            matrix = _product(matrix, matrix)
        matrix = [[x / sum(row) for x in row] for row in matrix]
    return matrix[0]


def simulate_7state_proofreading(
    variant="WT",
    next_dntp_uM=25.0,
    *,
    mismatch=True,
    time_s=None,
    k_px=None,
    k_exo=None,
    k_ext_max=None,
    k_close=None,
    k_off=4.0,
    k_ep=8.0,
    km_uM=60.0,
    incoming_uM=25.0,
):
    """Single encounter starting in S0. Rates in s^-1, concentrations in µM.

    S1 can reject the incoming nucleotide (S6). S4 can return to S3, cleave
    or dissociate (last two go to S6). The next encounter restarts at S0.
    'states' is finite-time when requested, otherwise the absorption limit.
    Error per million attempts assumes one mismatch challenge per thousand.
    """
    # Mismatch transfer, cleavage, maximal extension and induced-fit closure.
    profiles = {
        "WT": (180.0, 65.0, 5.0, 3.0),
        "D275A": (180.0, 0.06, 5.0, 3.0),
        "P286R": (0.85, 65.0, 36.0, 3.0),
        "induced_fit": (180.0, 65.0, 5.0, 24.0),
    }
    if variant not in profiles:
        raise ValueError(f"Unknown POLE profile {variant}")
    px, exo, vmax, close = profiles[variant]
    if not mismatch:
        px, vmax, close = px * 0.07, 180.0, 300.0
    px, exo, vmax, close = [
        d if x is None else x for x, d in zip((k_px, k_exo, k_ext_max, k_close), (px, exo, vmax, close))
    ]
    _check(px, exo, k_ep, k_off, next_dntp_uM, vmax)
    _check(km_uM, incoming_uM, close, exo + k_off, positive=True)
    ext = vmax * next_dntp_uM / (km_uM + next_dntp_uM)
    bind, reject, chem = 4 * incoming_uM, 97.0 if mismatch else 1.0, 110.0
    exit4 = exo + k_off + k_ep
    effective = ext + px * (exo + k_off) / exit4
    _check(effective, positive=True)
    # Integrated residence times include all returns from S4 to S3.
    burst = close / (close + reject)
    post_time = burst / effective
    exo_time = post_time * px / exit4
    extended = post_time * ext
    excised = exo_time * exo
    mean = 1 / bind + 1 / (close + reject) + burst / chem + post_time + exo_time
    states = [0.0] * 5 + [extended, 1 - extended]
    if time_s is not None:
        _check(time_s)
        states = _propagate(
            [
                {1: bind},
                {2: close, 6: reject},
                {3: chem},
                {4: px, 5: ext},
                {3: k_ep, 6: exo + k_off},
                {},
                {},
            ],
            time_s,
        )
    # Separate the two exit channels in S6 without adding a state.
    closed = max(0.0, 1 - states[0] - states[1]) * burst
    loss = max(0.0, closed - sum(states[2:6]))
    return dict(
        states=states,
        burst=max(0.0, closed - states[2]),
        extended=states[5],
        excised=loss * exo / (exo + k_off),
        exo_dissociated=loss * k_off / (exo + k_off),
        returns=loss * k_ep / (exo + k_off),
        p_extend=extended,
        p_excise=excised,
        mean_time_s=mean,
        velocity_nt_s=extended / mean,
        futile_dNMP_s=excised / mean,
        error_per_million=1000 * extended if mismatch else 0.0,
        k_px=px,
        k_exo=exo,
        k_ext=ext,
        k_ext_max=vmax,
        k_close=close,
        k_bind=bind,
        k_reject=reject,
        k_chem=chem,
        k_off=k_off,
        k_ep=k_ep,
        km_next_uM=km_uM,
        p_close=burst,
    )


def simulate_antimutator_cliff(k_px=180.0, rnr_flux=1.0, *, polymerase="POLE", polq=1.0, variant="WT"):
    """Steady fork at one transfer rate or a sweep over an iterable of rates.

    Rich-pool matched turnover estimates the demand for replacement dNTPs.
    RNR supply balances demand at half the reference local concentration.
    Four coincident shortage events gate the structural damage channel.
    """
    if not isinstance(k_px, (int, float)):
        return [
            simulate_antimutator_cliff(k, rnr_flux, polymerase=polymerase, polq=polq, variant=variant)
            for k in k_px
        ]
    if polymerase not in ("POLE", "POLD1"):
        raise ValueError("Unknown fork polymerase")
    _check(k_px)
    _check(rnr_flux, positive=True)
    _fraction(polq)
    matched = simulate_7state_proofreading(
        variant, mismatch=False, k_px=k_px * (0.07 if polymerase == "POLE" else 0.09)
    )
    idle = matched["p_excise"] / matched["p_extend"]
    stress = idle / rnr_flux
    pool = 1 / (1 + stress)
    point = simulate_7state_proofreading(variant, k_px=k_px)["error_per_million"] * pool
    velocity = matched["velocity_nt_s"] * pool
    breaks = stress**4
    mmej = polq * (0.002 + 0.38 * breaks)
    unresolved = (1 - polq) * breaks
    return dict(
        k_px=k_px,
        pool_fraction=pool,
        point=point,
        futile_dNMP_s=idle * velocity,
        fork_nt_s=velocity,
        gammaH2AX=breaks,
        mmej=mmej,
        dsb=unresolved,
        lethal_damage=point + mmej + 5 * unresolved,
    )


def simulate_dntp_mmr_mutation_rate(
    dntp=(25.0, 25.0, 25.0, 25.0),
    pole_het=False,
    msh2_het=False,
    *,
    v_max_mmr=95.0,
    k_m_mmr=1.6,
    proofreading=1.0,
):
    """A,C,G,T pools (µM) in a G-rich reporter context. Flux per 10^9 bases.

    Mass balance between arrival, saturable repair and unit-rate escape gives
    the positive root of a quadratic, evaluated without cancellation.
    """
    a, c, g, t = dntp
    _check(a, c, g, t, k_m_mmr, positive=True)
    _check(v_max_mmr, proofreading)
    insertion = 660 * (g + 0.32 * a + 0.18 * t) / c
    encounter = simulate_7state_proofreading(next_dntp_uM=g)
    bypass = encounter["p_extend"] / encounter["p_close"]
    raw = insertion * bypass * (2.65 if pole_het else 1.0) * proofreading
    capacity = v_max_mmr * (0.5 if msh2_het else 1.0)
    b = capacity + k_m_mmr - raw
    disc = math.hypot(b, 2 * math.sqrt(k_m_mmr * raw))
    escape = 2 * k_m_mmr * raw / (disc + b) if b >= 0 else (disc - b) / 2
    return dict(
        insertion=insertion,
        bypass=bypass,
        raw=raw,
        repaired=raw - escape,
        mutation_rate=escape,
        escape_fraction=escape / raw if raw else 0.0,
        v_max_mmr=capacity,
        k_m_mmr=k_m_mmr,
    )


def simulate_fe4s4_redox_handoff(stress=0.5, days=30.0, nac=False, polq_inhibitor=False):
    """Mean-field POLE/POLD1/POLA1/POLZ cluster loss and lesion fates.

    First-order loss represents oxidation followed by disassembly and
    turnover. PCNA-Ub recruits eta and remaining cluster-competent zeta.
    """
    _check(stress, days)
    exposure = stress * (0.55 if nac else 1.0) * days
    occupancy = math.exp(-0.043 * exposure)
    lost = 1 - occupancy
    hill, half = 5.0, 0.46
    ub = lost**hill / (half**hill + lost**hill)
    # Residual eta activity and cluster-dependent zeta extension.
    rep, tls = 3.2 * occupancy, ub * (12.0 + 6.0 * occupancy)
    collapsed = 16 * lost**3
    rescue = 0.08 if polq_inhibitor else 0.97
    id6, dsb = collapsed * rescue, collapsed * (1 - rescue)
    survival = math.exp(-0.006 * tls - 0.045 * id6 - 0.19 * dsb**2)
    return dict(
        occupancy=occupancy,
        turnover=lost,
        pcna_ub=ub,
        sbs_rep=rep,
        lost_half=half,
        hill=hill,
        sbs_tls=tls,
        id6=id6,
        dsb=dsb,
        survival=survival,
    )


def simulate_polb_ber_parp_cascade(ogg1=1.0, polb=0.3, parpi_uM=0.0, nr=False, *, oxo_g=1.0, ape1=1.0):
    """Synthetic steady incision, gap filling, NAD supply and collision hazards."""
    _check(ogg1, polb, parpi_uM, oxo_g, ape1)
    incision = oxo_g * ape1 * ogg1 / (0.8 + ogg1)
    ssb = incision / (0.06 + polb)
    flux_half, trap_half = 0.12, 1.5
    flux = 4 * ssb / (1 + parpi_uM / flux_half)
    nad = (1.6 if nr else 1.0) / (1 + 0.68 * flux)
    trapped = ssb * parpi_uM**2 / (trap_half**2 + parpi_uM**2)
    dsb = 0.04 * ssb + 2.4 * trapped
    senescence = 1 - math.exp(-0.32 / nad)
    return dict(
        incision=incision,
        ssb=ssb,
        parp_flux=flux,
        nad=nad,
        trapped=trapped,
        flux_half_uM=flux_half,
        trap_half_uM=trap_half,
        dsb=dsb,
        senescence=senescence,
        survival=(1 - senescence) * math.exp(-1.3 * dsb),
    )


def simulate_polg_mtdna_clonal_drift(
    h0=0.02,
    years=20,
    salvage=False,
    mth1=False,
    *,
    polrmt=1.0,
    oxo_g=1.0,
    alpha=1.17,
    mitophagy_threshold=0.56,
    parkin=1.0,
    copies=None,
    seed=42,
):
    """Annual 4977-bp deletion dynamics. Default is the mean-field trajectory.

    Supply copies for Wright-Fisher sampling of a finite effective population.
    Rates reported in each row apply to the interval starting at that year.
    """
    _fraction(h0, mitophagy_threshold)
    _check(polrmt, oxo_g, parkin, alpha)
    if (
        not isinstance(years, int)
        or years < 0
        or (copies is not None and (not isinstance(copies, int) or copies <= 0))
    ):
        raise ValueError("Expected nonnegative integer years and positive integer copies")
    rng = random.Random(seed)
    pool = 2.4 if salvage else 1.0
    cycles = 0.42 * polrmt * pool / (1 + pool)
    slip = 0.003 * polrmt * (1 + oxo_g * (0.15 if mth1 else 1.0)) / pool
    trajectory = []
    h = h0
    for year in range(years + 1):
        clearance = 0.12 * parkin * max(0.0, h - mitophagy_threshold)
        risk = 1 / (1 + math.exp(14 * (0.53 - h)))
        trajectory.append(
            dict(
                year=year, h=h, cycles=cycles, slippage=slip, clearance=clearance, cox_probability=risk
            )
        )
        if year == years:
            break
        h = min(1.0, max(0.0, h + (1 - h) * (slip + cycles * (alpha - 1) * h) - clearance))
        if copies is not None:
            h = sum(rng.random() < h for _ in range(copies)) / copies
    return {
        **trajectory[-1],
        "trajectory": trajectory,
        "alpha": alpha,
        "mitophagy_threshold": mitophagy_threshold,
    }


def simulate_rnapii_multitissue_rloop(velocity=2.9, rnaseh1=False):
    """Velocity in kb/min. Only cycling cells incur collision mortality."""
    _check(velocity, positive=True)
    splice_power, drip_power = 3.4, -6.0
    splicing = 0.035 * (velocity / 2) ** splice_power
    drip = (0.085 if rnaseh1 else 1.0) * (velocity / 1.8) ** drip_power
    collisions = 0.24 * drip
    neuron = math.exp(-3.8 * splicing)
    hsc = math.exp(-1.5 * splicing - collisions)
    return dict(
        velocity=velocity,
        mis_splicing=splicing,
        drip=drip,
        gammaH2AX=collisions,
        splice_power=splice_power,
        drip_power=drip_power,
        neuron=neuron,
        hsc=hsc,
        harmonic=2 * neuron * hsc / (neuron + hsc) if neuron + hsc else 0.0,
    )


@dataclass(frozen=True)
class PolymeraseProtocol:
    """Interventions held fixed from start_age until death or the horizon.

    None for polb or velocity selects the age-dependent baseline. k_px is
    the mismatch transfer rate. Pool multipliers are in A,C,G,T order.
    """

    name: str = "wildtype_aging"
    start_age: int = 0
    years: int = 120
    e2f: float = 1.0
    pcna: float = 1.0
    rnr_flux: float = 1.0
    pool_multipliers: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    polymerase: str = "POLE"
    variant: str = "WT"
    k_px: float | None = None
    pole_het: bool = False
    msh2_het: bool = False
    stress: float = 1.0
    nac: bool = False
    polq_inhibitor: bool = False
    ogg1: float = 1.0
    polb: float | None = None
    parpi_uM: float = 0.0
    nr: bool = False
    h0: float = 0.0
    salvage: bool = False
    mth1: bool = False
    polrmt: float = 1.0
    parkin: float = 1.0
    copies: int | None = None
    velocity: float | None = None
    rnaseh1: bool = False


_BUILTINS = {
    "wildtype_aging": {},
    "idling": dict(k_px=1700.0),
    "D275A": dict(variant="D275A"),
    "P286R": dict(variant="P286R"),
    "rnr_rescue": dict(k_px=1700.0, rnr_flux=2.0),
    "mmr_stress": dict(pole_het=True, msh2_het=True, pool_multipliers=(1.0, 1.0, 4.0, 1.0)),
    "redox": dict(stress=1.4, polq_inhibitor=True),
    "ber": dict(ogg1=2.0),
    "salvage": dict(salvage=True),
    "slow_rnap": dict(velocity=1.45),
    "slow_rnap_rnaseh1": dict(velocity=1.45, rnaseh1=True),
}


def list_builtin_protocols() -> list[str]:
    return list(_BUILTINS)


def get_builtin_protocol(name: str) -> PolymeraseProtocol:
    """Resolve a protocol name, suitable for dataclasses.replace overrides."""
    if name not in _BUILTINS:
        raise ValueError(f"Unknown polymerase protocol {name!r}")
    return PolymeraseProtocol(name=name, **_BUILTINS[name])


def run_polymerase_experiment(protocol: PolymeraseProtocol, seed: int = 42) -> dict:
    """Simulate annual stress, mutation accumulation and first mortality event.

    Also accepts a builtin name. A shared seed couples mortality draws across
    arms. Mortality is illustrative, in arbitrary synthetic hazard units.
    """
    if isinstance(protocol, str):
        protocol = get_builtin_protocol(protocol)
    p = protocol
    _check(p.start_age, p.stress)
    _check(p.e2f, p.pcna, p.rnr_flux, p.years, positive=True)
    if not isinstance(p.years, int):
        raise ValueError("years must be integral")
    rng = random.Random(seed)
    assembly = p.e2f * p.pcna
    rnr = p.rnr_flux * p.e2f
    px = simulate_7state_proofreading(p.variant, k_px=p.k_px)["k_px"]
    fork = simulate_antimutator_cliff(
        px, rnr, polymerase=p.polymerase, variant=p.variant, polq=0.08 if p.polq_inhibitor else 1.0
    )
    if len(p.pool_multipliers) != 4:
        raise ValueError("Expected four pool multipliers in A,C,G,T order")
    pools = tuple(25 * rnr * fork["pool_fraction"] * m for m in p.pool_multipliers)
    kinetic = simulate_7state_proofreading(p.variant, pools[2], k_px=px)
    control = simulate_7state_proofreading("WT", pools[2])
    repair = simulate_dntp_mmr_mutation_rate(
        pools, p.pole_het, p.msh2_het, proofreading=kinetic["p_extend"] / control["p_extend"]
    )
    history = []
    load, cumulative, h = 0.0, 0.0, p.h0
    death_age = None
    for step in range(p.years):
        age = p.start_age + step
        aging = min(1.0, age / 85)
        stress = (0.07 + 0.9 * aging**2 + 0.3 * h) * p.stress
        redox = simulate_fe4s4_redox_handoff(stress, 30, p.nac, p.polq_inhibitor)
        active = assembly * redox["occupancy"]
        ber = simulate_polb_ber_parp_cascade(
            p.ogg1, 1 - 0.75 * aging if p.polb is None else p.polb, p.parpi_uM, p.nr, oxo_g=stress
        )
        mito = simulate_polg_mtdna_clonal_drift(
            h,
            1,
            p.salvage,
            p.mth1,
            polrmt=p.polrmt,
            oxo_g=stress,
            parkin=p.parkin,
            copies=p.copies,
            seed=seed + step + 1,
        )
        h = mito["h"]
        rna = simulate_rnapii_multitissue_rloop(
            2 + 0.9 * aging if p.velocity is None else p.velocity, p.rnaseh1
        )
        load += (
            active * repair["mutation_rate"]
            + redox["sbs_tls"]
            + redox["id6"]
            + fork["mmej"]
            + ber["dsb"]
            + rna["gammaH2AX"]
        )
        hazard = (
            0.00006 * load
            + 0.002 * fork["dsb"]
            + 0.04 * (1 - redox["survival"])
            + 0.018 * mito["cox_probability"]
            + 0.016 * (1 - ber["survival"]) ** 2
            + 0.04 * (1 - rna["harmonic"]) ** 2
            + 0.001 / (1 + active * fork["fork_nt_s"])
        )
        cumulative += hazard
        history.append(
            dict(
                age=age + 1,
                active_replisomes=active,
                stress=stress,
                redox=redox,
                ber=ber,
                mito=mito,
                rnapii=rna,
                somatic_load=load,
                survival=math.exp(-cumulative),
            )
        )
        if rng.random() < -math.expm1(-hazard):
            death_age = age + 1
            break
    return dict(
        protocol=p.name,
        seed=seed,
        rnr_flux=rnr,
        dntp_uM=pools,
        assembly=assembly,
        proofreading=kinetic,
        fork=fork,
        mmr=repair,
        trajectory=history,
        somatic_load=load,
        death_age=death_age,
        censored=death_age is None,
    )


def compare_theories(protocols, seed=42):
    """Return matched-seed experiments in input order, retaining duplicate names."""
    return [run_polymerase_experiment(p, seed) for p in protocols]
