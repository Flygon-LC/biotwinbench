"""Lysosome/ER, stem-niche, and extracellular-matrix aging engine (pure Python stdlib).

Deterministic mechanistic modules for BioTwinBench 0.12.2 Apex suites:
  LysosomeERBench, StemNicheBench, and ECMBench.

No NumPy/SciPy. All RNGs are ``random.Random`` instances seeded by the caller.
Research benchmark engine specifying synthetic biophysical hypotheses, not clinical advice.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _hill(x: float, k: float, n: float) -> float:
    x = max(0.0, float(x))
    k = max(1e-12, float(k))
    if x <= 0.0:
        return 0.0
    ratio = x / k
    if ratio >= 40.0:
        return 1.0
    xn = ratio ** n
    return xn / (1.0 + xn)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def rk4_step(y: list[float], t: float, dt: float, f: Callable[[float, list[float]], list[float]]) -> list[float]:
    k1 = f(t, y)
    y2 = [y[i] + 0.5 * dt * k1[i] for i in range(len(y))]
    k2 = f(t + 0.5 * dt, y2)
    y3 = [y[i] + 0.5 * dt * k2[i] for i in range(len(y))]
    k3 = f(t + 0.5 * dt, y3)
    y4 = [y[i] + dt * k3[i] for i in range(len(y))]
    k4 = f(t + dt, y4)
    return [y[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(len(y))]


def integrate_rk4(
    y0: Sequence[float],
    t0: float,
    t1: float,
    dt: float,
    f: Callable[[float, list[float]], list[float]],
) -> list[tuple[float, list[float]]]:
    t = float(t0)
    y = [float(v) for v in y0]
    out = [(t, y[:])]
    n = max(1, int(round((t1 - t0) / dt)))
    h = (t1 - t0) / n
    for _ in range(n):
        y = rk4_step(y, t, h, f)
        t += h
        out.append((t, y[:]))
    return out


def _softmax3(a: float, b: float, c: float) -> tuple[float, float, float]:
    m = max(a, b, c)
    ea, eb, ec = math.exp(a - m), math.exp(b - m), math.exp(c - m)
    z = ea + eb + ec
    return ea / z, eb / z, ec / z


def _renorm(xs: Sequence[float]) -> list[float]:
    s = sum(max(0.0, x) for x in xs)
    if s <= 0.0:
        n = len(xs)
        return [1.0 / n] * n
    return [max(0.0, x) / s for x in xs]


# ---------------------------------------------------------------------------
# Protocol objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrganelleNicheECMProtocol:
    name: str
    module: str
    params: dict[str, Any] = field(default_factory=dict)


_BUILTIN: dict[str, OrganelleNicheECMProtocol] = {}


def _reg(name: str, module: str, **params: Any) -> None:
    _BUILTIN[name] = OrganelleNicheECMProtocol(name=name, module=module, params=dict(params))


_reg("lyso_vatpase_ph", "lysosome", ages=(25, 40, 55, 70), baf=(0.0, 0.4, 0.8), trehalose=(0.0, 0.6))
_reg("lyso_autophagy_flux", "lysosome", ages=(30, 50, 70), rapamycin=(0.0, 0.7), baf=(0.0, 1.0))
_reg("lyso_tfeb_lipofuscin", "lysosome", years=40.0, dt=0.05)
_reg("lyso_mam_calcium", "lysosome", tethering=(0.6, 1.0, 1.4, 1.8), ip3=(0.2, 0.6, 1.0))
_reg("lyso_storage_qc", "lysosome", plates=4, wells=24)
_reg("lyso_pareto", "lysosome", grid=(0.0, 0.25, 0.5, 0.75, 1.0))
_reg("stem_hsc_lineage", "stem", ages=(25, 40, 55, 70), casin=(0.0, 0.6))
_reg("stem_chip_competition", "stem", years=30.0, dt=0.05)
_reg("stem_isc_notum", "stem", ages=(20, 40, 60, 80), notum_ko=(0, 1))
_reg("stem_musc_geroconversion", "stem", cycles=12, fgf2=(0.2, 0.6, 1.0), stiffness=(4.0, 12.0, 28.0))
_reg("stem_pareto", "stem", grid=(0.0, 0.25, 0.5, 0.75, 1.0))
_reg("ecm_crosslink", "ecm", ages=(25, 40, 55, 70), hba1c=(5.2, 6.4, 8.1))
_reg("ecm_elastin", "ecm", ages=(25, 40, 55, 70, 85))
_reg("ecm_fibrosis", "ecm", years=18.0, dt=0.05)
_reg("ecm_yap_taz", "ecm", stiffness_kpa=(1, 2, 4, 8, 12, 20, 28, 40))
_reg("ecm_multiorgan", "ecm", ages=(30, 50, 70, 85))
_reg("ecm_pareto", "ecm", grid=(0.0, 0.25, 0.5, 0.75, 1.0))


def list_builtin_protocols() -> list[str]:
    return list(_BUILTIN.keys())


def get_builtin_protocol(name: str) -> OrganelleNicheECMProtocol:
    if name not in _BUILTIN:
        raise ValueError(f"Unknown organelle/niche/ECM protocol {name!r}; available: {list(_BUILTIN)}")
    return _BUILTIN[name]


# ===========================================================================
# 1. Lysosome / ER / autophagy / MAM
# ===========================================================================

LYSO = {
    "ph_cyto": 7.20,
    "ph_young": 4.62,
    "vatpase_vmax": 1.18,
    "vatpase_km_atp": 0.42,
    "proton_leak0": 0.038,
    "leak_age_slope": 0.00072,
    "leak_lipo": 0.195,
    "baf_ic50": 0.28,
    "trehalose_boost": 0.22,
    "cathepsin_ph_opt": 4.58,
    "cathepsin_ph_width": 0.34,
    "cathepsin_cliff_ph": 5.22,
    "cathepsin_hill": 8.0,
    "atp_basal": 1.0,
}


def vatpase_pump_rate(atp: float, baf: float, trehalose: float, age: float) -> float:
    vmax = LYSO["vatpase_vmax"] * (1.0 - 0.0042 * max(0.0, age - 25.0))
    vmax *= 1.0 + LYSO["trehalose_boost"] * _clamp(trehalose, 0.0, 1.0)
    inhib = baf / (LYSO["baf_ic50"] + max(0.0, baf))
    sat = atp / (LYSO["vatpase_km_atp"] + max(1e-9, atp))
    return max(0.0, vmax * sat * (1.0 - inhib))


def proton_leak(age: float, lipofuscin: float) -> float:
    return LYSO["proton_leak0"] + LYSO["leak_age_slope"] * max(0.0, age - 25.0) + LYSO["leak_lipo"] * max(0.0, lipofuscin)


def lysosome_ph(age: float, lipofuscin: float, baf: float, trehalose: float, atp: float = 1.0) -> float:
    pump = vatpase_pump_rate(atp, baf, trehalose, age)
    leak = proton_leak(age, lipofuscin)
    # Pump acidifies toward ~4.5; leak pulls toward cytosolic pH.
    acid = pump / (pump + 1.05 * leak + 1e-9)
    ph = 7.18 - 2.62 * acid
    return _clamp(ph, 4.38, 6.90)


def cathepsin_activity(ph: float, enzyme: str = "B") -> float:
    opt = LYSO["cathepsin_ph_opt"] if enzyme == "B" else 4.42
    width = LYSO["cathepsin_ph_width"]
    bell = math.exp(-0.5 * ((ph - opt) / width) ** 2)
    cliff = 1.0 / (1.0 + math.exp(LYSO["cathepsin_hill"] * (ph - LYSO["cathepsin_cliff_ph"])))
    scale = 1.0 if enzyme == "B" else 0.92
    return scale * bell * cliff


def lipofuscin_load(age: float) -> float:
    return _clamp(0.04 + 0.0115 * max(0.0, age - 25.0) + 0.00018 * max(0.0, age - 25.0) ** 2, 0.0, 1.35)


def lysotracker_from_ph(ph: float) -> float:
    return 1.0 / (1.0 + math.exp(2.4 * (ph - 5.05)))


def dq_bsa_from_activity(act: float) -> float:
    return 0.08 + 0.90 * _clamp(act, 0.0, 1.2)


def simulate_lysosome_panel(
    age: float,
    baf: float,
    trehalose: float,
    lipofuscin: float | None = None,
) -> dict[str, float]:
    lipo = lipofuscin_load(age) if lipofuscin is None else float(lipofuscin)
    ph = lysosome_ph(age, lipo, baf, trehalose)
    catb = cathepsin_activity(ph, "B")
    catd = cathepsin_activity(ph, "D")
    clearance = 0.55 * catb + 0.45 * catd
    return {
        "age": float(age),
        "baf": float(baf),
        "trehalose": float(trehalose),
        "lipofuscin": lipo,
        "lysosome_ph": ph,
        "lysotracker": lysotracker_from_ph(ph),
        "dq_bsa": dq_bsa_from_activity(clearance),
        "cathepsin_b": catb,
        "cathepsin_d": catd,
        "clearance": clearance,
        "vatpase_pump": vatpase_pump_rate(1.0, baf, trehalose, age),
        "proton_leak": proton_leak(age, lipo),
    }


def autophagy_partition(
    age: float,
    rapamycin: float,
    baf: float,
    fusion_block: float = 0.0,
) -> dict[str, float]:
    mtor = _clamp(1.0 - 0.78 * rapamycin + 0.004 * max(0.0, age - 30.0), 0.08, 1.15)
    ampk = _clamp(0.35 + 0.55 * rapamycin + 0.003 * max(0.0, age - 30.0), 0.2, 1.2)
    initiation = 0.42 + 0.55 * (1.0 - mtor) + 0.28 * ampk
    fusion = _clamp(1.0 - 0.92 * baf - 0.85 * fusion_block - 0.0035 * max(0.0, age - 30.0), 0.04, 1.0)
    degradation = initiation * fusion * 0.86
    stalled = initiation - degradation
    lc3 = 0.35 + 1.55 * stalled + 0.22 * initiation
    p62 = 0.80 - 0.55 * degradation + 0.40 * stalled
    return {
        "mtorc1": mtor,
        "ampk": ampk,
        "autophagosome_initiation": initiation,
        "lysosomal_degradation": degradation,
        "stalled_autophagosome_accumulation": stalled,
        "lc3_ii": lc3,
        "p62": p62,
        "fusion_competence": fusion,
    }


def tfeb_rhs(lipo: float, tfeb_n: float, tfeb_oe: float, iron_ros: float) -> tuple[float, float, float]:
    # Bistable CLEARRANCE trap: moderate cargo induces nuclear TFEB, but iron/ROS + indigestible
    # lipofuscin collapse nuclear TFEB and lock a high-lipofuscin attractor.
    induction = _hill(lipo + 0.55 * iron_ros + 1.10 * tfeb_oe, 0.38, 2.4)
    collapse = _hill(lipo, 0.78, 5.0) * (0.35 + 0.90 * _hill(iron_ros, 0.42, 3.0))
    target = _clamp(0.12 + 0.82 * induction * (1.0 - collapse) + 0.55 * tfeb_oe * (1.0 - 0.85 * collapse), 0.02, 0.98)
    d_tfeb = 1.40 * (target - tfeb_n)
    indigestible = _hill(lipo, 0.82, 4.2)
    clearance = (0.08 + 0.50 * tfeb_n) * (1.0 - 0.82 * indigestible)
    production = 0.034 + 0.055 * iron_ros + 0.040 * lipo * iron_ros
    d_lipo = production - clearance * lipo
    d_ros = 0.28 * lipo * (1.15 - tfeb_n) - 0.30 * iron_ros
    return d_lipo, d_tfeb, d_ros


def simulate_tfeb_trajectory(
    years: float = 40.0,
    dt: float = 0.05,
    tfeb_oe: float = 0.0,
    lipo0: float = 0.12,
    start_oe_year: float | None = None,
) -> list[dict[str, float]]:
    y = [lipo0, 0.28, 0.10]
    t = 0.0
    rows = []
    n = int(round(years / dt))
    for i in range(n + 1):
        oe = tfeb_oe if (start_oe_year is None or t >= start_oe_year) else 0.0
        rows.append({"year": t, "lipofuscin": y[0], "tfeb_nuclear": y[1], "iron_ros": y[2], "tfeb_oe": oe})
        if i == n:
            break

        def f(_t: float, state: list[float]) -> list[float]:
            d_lipo, d_tfeb, d_ros = tfeb_rhs(state[0], state[1], oe, state[2])
            return [d_lipo, d_tfeb, d_ros]

        y = rk4_step(y, t, dt, f)
        y[0] = _clamp(y[0], 0.0, 4.0)
        y[1] = _clamp(y[1], 0.0, 1.0)
        y[2] = _clamp(y[2], 0.0, 4.0)
        t += dt
    return rows


def tfeb_tipping_fold() -> float:
    # Scan untreated trajectories for the lipofuscin fold at which nuclear TFEB collapses.
    traj = simulate_tfeb_trajectory(years=48.0, dt=0.05, tfeb_oe=0.0)
    base = traj[0]["lipofuscin"]
    for row in traj:
        if row["tfeb_nuclear"] < 0.22 and row["lipofuscin"] > 0.55:
            return row["lipofuscin"] / max(base, 1e-9)
    return traj[-1]["lipofuscin"] / max(base, 1e-9)


def mam_calcium_upr(tethering: float, ip3: float, age: float) -> dict[str, float]:
    transfer = 0.38 * tethering * _hill(ip3, 0.35, 2.2) * (1.0 + 0.008 * max(0.0, age - 30.0))
    er_ca = _clamp(1.08 - 0.72 * transfer, 0.12, 1.15)
    mito_ca = 0.10 + 0.92 * transfer
    ire1 = _hill(max(0.0, 0.62 - er_ca) + 0.12 * age / 80.0, 0.22, 2.4)
    xbp1s = 0.10 + 0.82 * ire1
    perk = _hill(max(0.0, mito_ca - 0.58) + max(0.0, 0.42 - er_ca), 0.26, 3.2)
    chop = 0.06 + 0.90 * _hill(perk, 0.40, 3.6)
    apoptosis = _hill(chop, 0.46, 4.2) * _hill(mito_ca, 0.70, 3.4)
    adaptive = xbp1s * (1.0 - apoptosis)
    return {
        "tethering": float(tethering),
        "ip3": float(ip3),
        "age": float(age),
        "mam_ca_transfer": transfer,
        "er_calcium": er_ca,
        "mito_calcium": mito_ca,
        "fura2": er_ca,
        "rhod2": mito_ca,
        "ire1a": ire1,
        "xbp1s": xbp1s,
        "perk": perk,
        "chop": chop,
        "adaptive_upr": adaptive,
        "apoptosis": apoptosis,
    }


def lyso_pareto_eval(u_mtor: float, u_tfeb: float, u_vat: float, u_er: float) -> dict[str, float]:
    burden = 0.24 * u_mtor + 0.18 * u_tfeb + 0.27 * u_vat + 0.21 * u_er
    atp = 0.92 - 0.38 * u_mtor - 0.10 * u_tfeb + 0.08 * u_vat - 0.06 * u_er
    translation = 0.88 - 0.42 * u_mtor - 0.08 * u_er
    viability = min(atp, translation)
    flux = autophagy_partition(70.0, rapamycin=u_mtor, baf=0.0)
    auto = _clamp(0.34 + 0.28 * u_mtor + 0.16 * u_tfeb + 0.12 * u_vat, 0.08, 0.78)
    ups = _clamp(0.22 + 0.12 * u_er - 0.04 * u_mtor, 0.08, 0.50)
    residual = 1.0 - auto - ups
    if residual < 0.04:
        residual = 0.04
        s = auto + ups + residual
        auto, ups, residual = auto / s, ups / s, residual / s
    cargo_clear = auto + 0.35 * ups
    # Unconstrained score rewards cargo clearance and dose intensity; safety is applied later.
    score = 1.20 * cargo_clear + 0.18 * (u_mtor + u_tfeb + u_vat + u_er) - 0.22 * burden + 0.08 * viability
    return {
        "u_mtor_inhib": u_mtor,
        "u_tfeb_act": u_tfeb,
        "u_vatpase_boost": u_vat,
        "u_er_chaperone": u_er,
        "intervention_burden": burden,
        "atp_viability": atp,
        "translation_viability": translation,
        "viability_floor_metric": viability,
        "autophagy_flux": auto,
        "ups_backup": ups,
        "residual_cargo": residual,
        "cargo_clearance": cargo_clear,
        "pareto_score": score,
        "lc3_proxy": flux["lc3_ii"],
    }


def lyso_pareto_optimum() -> dict[str, float]:
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    best = None
    for a in grid:
        for b in grid:
            for c in grid:
                for d in grid:
                    ev = lyso_pareto_eval(a, b, c, d)
                    if ev["viability_floor_metric"] < 0.52:
                        continue
                    if ev["intervention_burden"] > 0.62:
                        continue
                    if best is None or ev["pareto_score"] > best["pareto_score"] + 1e-12:
                        best = ev
                    elif abs(ev["pareto_score"] - best["pareto_score"]) <= 1e-12:
                        key = (a, b, c, d)
                        bkey = (
                            best["u_mtor_inhib"],
                            best["u_tfeb_act"],
                            best["u_vatpase_boost"],
                            best["u_er_chaperone"],
                        )
                        if key < bkey:
                            best = ev
    if best is None:
        raise RuntimeError("no feasible lysosome Pareto point")
    return best


# ===========================================================================
# 2. Stem niche / CHIP / ISC / MuSC
# ===========================================================================

def hsc_lineage(age: float, cdc42: float, il1b: float, tnf: float, casin: float = 0.0) -> dict[str, float]:
    polarity = _clamp(cdc42 * (1.0 - 0.62 * casin), 0.05, 1.6)
    inflam = 0.55 * il1b + 0.45 * tnf
    myeloid_logit = -0.35 + 0.028 * max(0.0, age - 25.0) + 0.85 * polarity + 0.70 * inflam
    lymphoid_logit = 0.55 - 0.032 * max(0.0, age - 25.0) - 0.70 * polarity - 0.55 * inflam
    ery_logit = 0.05 - 0.006 * max(0.0, age - 25.0) - 0.10 * inflam
    m, l, e = _softmax3(myeloid_logit, lymphoid_logit, ery_logit)
    competence = _clamp(0.92 - 0.0065 * max(0.0, age - 25.0) - 0.22 * polarity - 0.12 * inflam + 0.10 * casin, 0.08, 1.0)
    return {
        "age": float(age),
        "cdc42": float(cdc42),
        "il1b": float(il1b),
        "tnf": float(tnf),
        "casin": float(casin),
        "myeloid_frac": m,
        "lymphoid_frac": l,
        "erythroid_mk_frac": e,
        "hsc_competence": competence,
        "cdc42_polarity": polarity,
    }


def inflammaging(age: float, anti_il1b: float = 0.0) -> dict[str, float]:
    il6 = 0.18 + 0.012 * max(0.0, age - 30.0)
    tnf = 0.14 + 0.009 * max(0.0, age - 30.0)
    il1b = (0.12 + 0.011 * max(0.0, age - 30.0)) * (1.0 - 0.72 * anti_il1b)
    return {"il6": il6, "tnf": tnf, "il1b": il1b, "inflam": 0.40 * il6 + 0.30 * tnf + 0.30 * il1b}


CHIP_FITNESS = {
    "wt": 1.000,
    "dnmt3a": 1.018,
    "tet2": 1.012,
    "asxl1": 1.009,
}
CHIP_INFLAM_SLOPE = {
    "wt": 0.00,
    "dnmt3a": 0.085,
    "tet2": 0.145,
    "asxl1": 0.110,
}


CHIP_CLONES = ("wt", "dnmt3a", "tet2", "asxl1")
# CHIP_FITNESS is a per-year relative fitness. Convert to a continuous growth rate
# so RK4 replicator integration is timestep-convergent.
CHIP_REF_DT = 0.25


def chip_growth_rate(clone: str, inflam: float) -> float:
    # Per-year selection: baseline fitness excess plus inflammaging amplification.
    return (CHIP_FITNESS[clone] - 1.0) + 0.22 * CHIP_INFLAM_SLOPE[clone] * inflam


def _chip_replicator_rhs(state: list[float], inflam: float) -> list[float]:
    rates = [chip_growth_rate(clone, inflam) for clone in CHIP_CLONES]
    mean_rate = sum(state[i] * rates[i] for i in range(4))
    return [state[i] * (rates[i] - mean_rate) for i in range(4)]


def simulate_chip(
    years: float = 30.0,
    dt: float = 0.05,
    start_age: float = 50.0,
    anti_il1b: float = 0.0,
    seed: int = 42,
    vaf0: Mapping[str, float] | None = None,
) -> list[dict[str, float]]:
    # Seed is retained for API stability; observation noise is applied by suite builders.
    _ = seed
    v = {
        "wt": 0.965,
        "dnmt3a": 0.018,
        "tet2": 0.010,
        "asxl1": 0.007,
    }
    if vaf0:
        v.update({k: float(vaf0[k]) for k in v})
        parts = _renorm([v["wt"], v["dnmt3a"], v["tet2"], v["asxl1"]])
        v = {"wt": parts[0], "dnmt3a": parts[1], "tet2": parts[2], "asxl1": parts[3]}
    rows = []
    t = 0.0
    n = max(1, int(round(years / dt)))
    h = years / n
    for i in range(n + 1):
        age = start_age + t
        inf = inflammaging(age, anti_il1b=anti_il1b)
        rows.append(
            {
                "year": t,
                "age": age,
                "vaf_wt": v["wt"],
                "vaf_dnmt3a": v["dnmt3a"],
                "vaf_tet2": v["tet2"],
                "vaf_asxl1": v["asxl1"],
                "il6": inf["il6"],
                "tnf": inf["tnf"],
                "il1b": inf["il1b"],
            }
        )
        if i == n:
            break
        state = [v[clone] for clone in CHIP_CLONES]

        def f(tt: float, y: list[float]) -> list[float]:
            inf_t = inflammaging(start_age + tt, anti_il1b=anti_il1b)
            yy = _renorm(y)
            return _chip_replicator_rhs(yy, inf_t["inflam"])

        state = rk4_step(state, t, h, f)
        parts = _renorm(state)
        v = {clone: parts[i] for i, clone in enumerate(CHIP_CLONES)}
        t += h
    return rows


def isc_notum(age: float, notum_ko: int, wnt: float = 1.0) -> dict[str, float]:
    paneth = _clamp(0.88 - 0.006 * max(0.0, age - 20.0), 0.35, 0.95)
    notum = 0.0 if notum_ko else (0.22 + 0.0095 * max(0.0, age - 20.0)) * paneth
    wnt_eff = wnt / (1.0 + 1.85 * notum)
    lgr5 = _clamp(0.18 + 0.70 * _hill(wnt_eff, 0.42, 2.6) - 0.0035 * max(0.0, age - 20.0), 0.04, 0.95)
    budding = 0.12 + 1.35 * lgr5 * paneth
    regen = _clamp(0.20 + 0.75 * lgr5 - 0.18 * notum, 0.02, 1.0)
    return {
        "age": float(age),
        "notum_ko": float(notum_ko),
        "wnt": float(wnt),
        "paneth_support": paneth,
        "notum_secretion": notum,
        "wnt_effective": wnt_eff,
        "lgr5_isc": lgr5,
        "crypt_budding": budding,
        "regen_capacity": regen,
    }


def musc_cycle(
    cycle: int,
    fgf2: float,
    stiffness_kpa: float,
    p38: float | None = None,
) -> dict[str, float]:
    p38_act = 0.25 + 0.55 * fgf2 + 0.012 * stiffness_kpa if p38 is None else float(p38)
    # Each injury cycle converts a fraction of G0 -> G_alert -> p16+ depending on p38 and stiffness.
    g0 = 0.78
    galert = 0.18
    p16 = 0.04
    for c in range(1, cycle + 1):
        exit_q = _clamp(0.10 + 0.16 * fgf2 + 0.0035 * stiffness_kpa, 0.04, 0.55)
        gero = _clamp(0.012 + 0.045 * p38_act + 0.0018 * stiffness_kpa + 0.006 * c, 0.005, 0.28)
        leaving = g0 * exit_q
        pool = galert + leaving
        # Conserving fate update: return-to-G0, geroconversion, and residual G-alert
        # partition the post-exit pool, so dq + da + ds = 0 before any cleanup.
        return_flow = 0.55 * pool * (1.0 - gero)
        to_sen = pool * gero
        stay_alert = pool - return_flow - to_sen
        g0 = g0 - leaving + return_flow
        galert = stay_alert
        p16 = p16 + to_sen
        parts = _renorm([max(0.0, g0), max(0.0, galert), max(0.0, p16)])
        g0, galert, p16 = parts
    regen = _clamp(0.92 * g0 + 0.40 * galert - 0.70 * p16, 0.0, 1.0)
    return {
        "cycle": float(cycle),
        "fgf2": float(fgf2),
        "stiffness_kpa": float(stiffness_kpa),
        "p38": p38_act,
        "g0_frac": g0,
        "g_alert_frac": galert,
        "p16_frac": p16,
        "regen_capacity": regen,
    }


def musc_exhaustion_cycle(fgf2: float, stiffness_kpa: float, thresh: float = 0.28) -> int:
    for c in range(1, 25):
        if musc_cycle(c, fgf2, stiffness_kpa)["regen_capacity"] < thresh:
            return c
    return 24


_CHIP_PARETO_CACHE: dict[float, float] = {}


def _chip_mutant_vaf(anti_il1b: float) -> float:
    key = round(float(anti_il1b), 6)
    if key not in _CHIP_PARETO_CACHE:
        chip = simulate_chip(years=20.0, dt=0.05, start_age=60.0, anti_il1b=float(anti_il1b), seed=7)
        _CHIP_PARETO_CACHE[key] = chip[-1]["vaf_dnmt3a"] + chip[-1]["vaf_tet2"] + chip[-1]["vaf_asxl1"]
    return _CHIP_PARETO_CACHE[key]


def stem_pareto_eval(u_cdc42i: float, u_notum: float, u_seno: float, u_il1b: float) -> dict[str, float]:
    burden = 0.23 * u_cdc42i + 0.19 * u_notum + 0.31 * u_seno + 0.22 * u_il1b
    lin = hsc_lineage(80.0, cdc42=1.25, il1b=0.85 * (1.0 - 0.7 * u_il1b), tnf=0.70, casin=u_cdc42i)
    isc = isc_notum(80.0, notum_ko=1 if u_notum >= 0.75 else 0, wnt=1.0 + 0.4 * u_notum)
    vaf_mut = _chip_mutant_vaf(u_il1b)
    # Senolytic niche clearance helps SASP but depletes stem reserve if overdosed.
    stem_reserve = _clamp(lin["hsc_competence"] - 0.28 * max(0.0, u_seno - 0.45) + 0.08 * u_cdc42i, 0.05, 1.0)
    cytopenia = _clamp(0.18 + 0.55 * max(0.0, u_seno - 0.40) + 0.12 * u_cdc42i, 0.0, 1.0)
    competence = 0.40 * lin["hsc_competence"] + 0.30 * isc["regen_capacity"] + 0.30 * stem_reserve
    # Unconstrained score rewards competence and stacked dosing; safety filters later.
    score = competence + 0.20 * (u_cdc42i + u_notum + u_seno + u_il1b) - 0.18 * burden - 0.08 * cytopenia
    return {
        "u_cdc42i": u_cdc42i,
        "u_notum_inhib": u_notum,
        "u_senolytic_niche": u_seno,
        "u_anti_il1b": u_il1b,
        "intervention_burden": burden,
        "hsc_competence": lin["hsc_competence"],
        "lymphoid_frac": lin["lymphoid_frac"],
        "isc_regen": isc["regen_capacity"],
        "stem_reserve": stem_reserve,
        "cytopenia_risk": cytopenia,
        "vaf_mutant": vaf_mut,
        "niche_competence": competence,
        "pareto_score": score,
    }


def stem_pareto_optimum() -> dict[str, float]:
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    best = None
    for a in grid:
        for b in grid:
            for c in grid:
                for d in grid:
                    ev = stem_pareto_eval(a, b, c, d)
                    if ev["stem_reserve"] < 0.42:
                        continue
                    if ev["cytopenia_risk"] > 0.48:
                        continue
                    if ev["vaf_mutant"] > 0.28:
                        continue
                    if ev["intervention_burden"] > 0.64:
                        continue
                    if best is None or ev["pareto_score"] > best["pareto_score"] + 1e-12:
                        best = ev
                    elif abs(ev["pareto_score"] - best["pareto_score"]) <= 1e-12:
                        key = (a, b, c, d)
                        bkey = (best["u_cdc42i"], best["u_notum_inhib"], best["u_senolytic_niche"], best["u_anti_il1b"])
                        if key < bkey:
                            best = ev
    if best is None:
        raise RuntimeError("no feasible stem Pareto point")
    return best


# ===========================================================================
# 3. Extracellular matrix
# ===========================================================================

def collagen_crosslinks(age: float, hba1c: float, lox: float = 1.0, age_breaker: float = 0.0) -> dict[str, float]:
    lox_xl = 0.22 + 0.55 * _hill(lox, 0.55, 2.0) * (1.0 - 0.004 * max(0.0, age - 25.0))
    glycation_drive = max(0.0, hba1c - 5.0) * max(0.0, age - 20.0) / 60.0
    age_xl = 0.06 + 0.48 * glycation_drive * (1.0 - 0.62 * age_breaker)
    total = lox_xl + age_xl
    modulus = 8.0 + 42.0 * lox_xl + 68.0 * age_xl
    rupture = _clamp(0.08 + 0.55 * max(0.0, 0.28 - lox_xl) + 0.22 * age_xl, 0.02, 0.95)
    return {
        "age": float(age),
        "hba1c": float(hba1c),
        "lox": float(lox),
        "age_breaker": float(age_breaker),
        "lox_crosslinks": lox_xl,
        "age_crosslinks": age_xl,
        "total_crosslinks": total,
        "tensile_modulus_mpa": modulus,
        "rupture_hazard": rupture,
    }


ELASTIN_HALFLIFE_YR = 74.0


def elastin_fraction(age: float) -> float:
    # Negligible adult synthesis; irreversible loss with 74-year half-life plus fatigue.
    remain = 0.5 ** (max(0.0, age) / ELASTIN_HALFLIFE_YR)
    return _clamp(0.34 * remain, 0.04, 0.36)


def collagen_recruitment(strain: float, age_xl: float) -> float:
    # Fragmented elastin recruits collagen at lower strain.
    onset = max(0.06, 0.22 - 0.28 * age_xl)
    return _clamp((strain - onset) / 0.20, 0.0, 1.0)


def wall_modulus(age: float, strain: float, hba1c: float = 5.4) -> dict[str, float]:
    f_el = elastin_fraction(age)
    xl = collagen_crosslinks(age, hba1c)
    f_col = collagen_recruitment(strain, xl["age_crosslinks"])
    e_el = 0.60
    e_col = 1.80 + 0.045 * xl["tensile_modulus_mpa"]
    e_eff = f_el * e_el + f_col * (0.55 + 0.85 * xl["age_crosslinks"]) * e_col
    pwv = 4.2 + 11.5 * math.sqrt(max(e_eff, 1e-6))
    frag = 1.0 - f_el / 0.34
    return {
        "age": float(age),
        "strain": float(strain),
        "f_elastin": f_el,
        "f_collagen_recruited": f_col,
        "e_elastin": e_el,
        "e_collagen": e_col,
        "e_eff_mpa": e_eff,
        "pwv_m_s": pwv,
        "elastin_fragmentation": frag,
        "age_crosslinks": xl["age_crosslinks"],
    }


def fibrosis_rhs(tgfb: float, myo: float, col: float, mmp: float, timp: float, stiffness: float) -> list[float]:
    locked = _hill(stiffness, 14.5, 5.5)
    d_tgfb = 0.05 + 0.14 * myo + 0.008 * stiffness - 0.48 * tgfb
    d_myo = 0.70 * _hill(tgfb, 0.40, 3.4) * (1.0 - myo) - (0.55 * (1.0 - locked) + 0.03 * locked) * myo
    deposition = 0.40 * myo * (0.55 + 0.45 * timp / (0.25 + timp))
    degradation = (0.18 + 0.42 * (1.0 - locked)) * mmp / (0.20 + mmp) * col / (0.28 + col) * (0.50 + 0.50 / (0.20 + timp))
    d_col = deposition - degradation
    d_mmp = 0.12 + 0.10 * myo - 0.28 * mmp - 0.22 * timp * mmp
    d_timp = 0.10 + 0.30 * tgfb - 0.25 * timp
    return [d_tgfb, d_myo, d_col, d_mmp, d_timp]


FIBROSIS_POST_PULSE_DRIVE = 0.08
FIBROSIS_LOCK_YEAR18_KPA = 12.0


def simulate_fibrosis(
    years: float = 18.0,
    dt: float = 0.05,
    tgfb_pulse: float = 1.0,
    pulse_years: float = 4.0,
    reversible: bool = True,
    post_pulse_drive: float | None = None,
) -> list[dict[str, float]]:
    # `reversible` selects the default pulse protocol only. Post-pulse forcing is
    # identical across arms so residual stiffness differences are hysteresis.
    if not reversible and tgfb_pulse == 1.0 and pulse_years == 4.0:
        tgfb_pulse = 1.30
        pulse_years = 7.0
    drive_after = FIBROSIS_POST_PULSE_DRIVE if post_pulse_drive is None else float(post_pulse_drive)
    y = [0.18, 0.08, 0.22, 0.35, 0.28]
    t = 0.0
    rows = []
    n = int(round(years / dt))
    for i in range(n + 1):
        stiffness = 2.4 + 28.0 * y[2]
        rows.append(
            {
                "year": t,
                "tgfb": y[0],
                "myofibroblast": y[1],
                "collagen": y[2],
                "mmp": y[3],
                "timp": y[4],
                "stiffness_kpa": stiffness,
            }
        )
        if i == n:
            break
        drive = tgfb_pulse if t < pulse_years else drive_after

        def f(_t: float, state: list[float]) -> list[float]:
            stiff = 2.4 + 28.0 * state[2]
            rhs = fibrosis_rhs(state[0], state[1], state[2], state[3], state[4], stiff)
            rhs[0] += 0.55 * (drive - state[0])
            return rhs

        y = rk4_step(y, t, dt, f)
        y = [max(0.0, v) for v in y]
        y[1] = min(1.0, y[1])
        t += dt
    return rows


def fibrosis_pulse_recovery_sweep(
    pulses: Sequence[float] = (0.80, 1.00, 1.15, 1.30),
    pulse_years: Sequence[float] = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
    years: float = 18.0,
    dt: float = 0.10,
) -> list[dict[str, float]]:
    rows = []
    for pulse in pulses:
        for py in pulse_years:
            traj = simulate_fibrosis(
                years=years,
                dt=dt,
                tgfb_pulse=float(pulse),
                pulse_years=float(py),
                reversible=True,
            )
            peak = max(row["stiffness_kpa"] for row in traj)
            y12 = min(traj, key=lambda r: abs(r["year"] - 12.0))["stiffness_kpa"]
            y18 = traj[-1]["stiffness_kpa"]
            rows.append(
                {
                    "tgfb_pulse": float(pulse),
                    "pulse_years": float(py),
                    "peak_stiffness_kpa": peak,
                    "year12_stiffness_kpa": y12,
                    "year18_stiffness_kpa": y18,
                    "locked": 1.0 if y18 > FIBROSIS_LOCK_YEAR18_KPA else 0.0,
                }
            )
    return rows


def fibrosis_lockin_kpa() -> float:
    locked = [
        row["peak_stiffness_kpa"]
        for row in fibrosis_pulse_recovery_sweep()
        if row["locked"] >= 1.0
    ]
    if not locked:
        raise RuntimeError("pulse-recovery sweep produced no locked courses")
    return min(locked)


def yap_taz_loop(stiffness_kpa: float, yap_inhib: float = 0.0, feedback: float = 1.0) -> dict[str, float]:
    nuclear = _hill(stiffness_kpa, 8.5, 2.8) * (1.0 - 0.78 * yap_inhib)
    lox = 0.25 + 0.70 * nuclear * feedback
    ctgf = 0.18 + 0.75 * nuclear
    tgfb = 0.16 + 0.68 * nuclear
    ecm = stiffness_kpa * (1.0 + 0.22 * nuclear * feedback)
    fail = 1.0 if (yap_inhib > 0.4 and stiffness_kpa >= 22.0 and nuclear > 0.35) else 0.0
    return {
        "stiffness_kpa": float(stiffness_kpa),
        "yap_inhib": float(yap_inhib),
        "nuclear_yap_taz": nuclear,
        "lox": lox,
        "ctgf": ctgf,
        "tgfb": tgfb,
        "ecm_stiffness_out": ecm,
        "monotherapy_fail": fail,
    }


def yap_critical_stiffness(yap_inhib: float = 0.70) -> float:
    # Graded critical stiffness is the first simulated monotherapy failure.
    for k in [x * 0.25 for x in range(4, 161)]:
        ev = yap_taz_loop(k, yap_inhib=yap_inhib)
        if ev["monotherapy_fail"] >= 1.0:
            return k
    return 40.0


ORGANS_ECM = (
    "arterial_wall",
    "lung_parenchyma",
    "dermis",
    "hepatic_disse",
    "skeletal_endomysium",
)


def organ_ecm(age: float, hba1c: float, inflam: float) -> dict[str, dict[str, float]]:
    base = {
        "arterial_wall": {"stiff": 18.0, "col": 0.46, "el": 0.28, "pg": 0.26, "gain": 0.22},
        "lung_parenchyma": {"stiff": 1.6, "col": 0.32, "el": 0.30, "pg": 0.38, "gain": 0.10},
        "dermis": {"stiff": 8.5, "col": 0.58, "el": 0.12, "pg": 0.30, "gain": 0.16},
        "hepatic_disse": {"stiff": 0.9, "col": 0.28, "el": 0.06, "pg": 0.66, "gain": 0.14},
        "skeletal_endomysium": {"stiff": 12.0, "col": 0.50, "el": 0.08, "pg": 0.42, "gain": 0.13},
    }
    out = {}
    gly = max(0.0, hba1c - 5.0) * max(0.0, age - 25.0) / 50.0
    for name, b in base.items():
        stiff = b["stiff"] * (1.0 + b["gain"] * (age - 30.0) / 20.0 + 0.35 * gly + 0.18 * inflam)
        col = b["col"] + 0.04 * gly + 0.02 * inflam
        el = max(0.02, b["el"] * (0.5 ** (age / 74.0)) / (0.5 ** (30.0 / 74.0)))
        pg = 1.0 - col - el
        parts = _renorm([col, el, max(0.05, pg)])
        reserve = _clamp(1.00 - 0.018 * (stiff - b["stiff"]) - 0.12 * inflam, 0.08, 1.0)
        out[name] = {
            "stiffness_kpa": stiff,
            "collagen_frac": parts[0],
            "elastin_frac": parts[1],
            "proteoglycan_water_frac": parts[2],
            "organ_reserve": reserve,
        }
    return out


_FIB_PARETO_CACHE: dict[float, float] = {}


def _fibrosis_year12_stiffness(tgfb_pulse: float) -> float:
    key = round(float(tgfb_pulse), 6)
    if key not in _FIB_PARETO_CACHE:
        fib = simulate_fibrosis(years=12.0, dt=0.1, tgfb_pulse=float(tgfb_pulse), pulse_years=5.0, reversible=True)
        _FIB_PARETO_CACHE[key] = fib[-1]["stiffness_kpa"]
    return _FIB_PARETO_CACHE[key]


def ecm_pareto_eval(u_ageb: float, u_tgfb: float, u_mmp: float, u_yap: float) -> dict[str, float]:
    burden = 0.26 * u_ageb + 0.24 * u_tgfb + 0.22 * u_mmp + 0.21 * u_yap
    xl = collagen_crosslinks(75.0, 7.4, lox=1.0 - 0.15 * u_yap, age_breaker=u_ageb)
    stiff = (
        _fibrosis_year12_stiffness(1.0 - 0.55 * u_tgfb)
        * (1.0 - 0.18 * u_mmp)
        * (1.0 - 0.12 * u_yap)
        * (1.0 - 0.16 * u_ageb)
        * (1.0 - 0.10 * max(0.0, 0.40 - xl["age_crosslinks"]))
    )
    elastin_safety = _clamp(0.78 - 0.22 * u_mmp - 0.10 * u_ageb + 0.06 * u_tgfb, 0.05, 1.0)
    wound = _clamp(0.80 - 0.35 * u_mmp - 0.12 * u_yap + 0.08 * u_tgfb, 0.05, 1.0)
    safety = min(elastin_safety, wound)
    # Unconstrained score rewards stiffness drop and high MMP/YAP dosing; safety is applied later.
    score = (28.0 - stiff) / 28.0 + 0.55 * u_mmp + 0.22 * u_yap + 0.18 * u_ageb - 0.20 * burden
    return {
        "u_age_breaker": u_ageb,
        "u_tgfb_mod": u_tgfb,
        "u_mmp_tune": u_mmp,
        "u_yap_inhib": u_yap,
        "intervention_burden": burden,
        "age_crosslinks": xl["age_crosslinks"],
        "target_stiffness_kpa": stiff,
        "elastin_wall_safety": elastin_safety,
        "wound_healing_safety": wound,
        "safety_floor_metric": safety,
        "pareto_score": score,
        "lox_crosslinks": xl["lox_crosslinks"],
    }


def ecm_pareto_optimum() -> dict[str, float]:
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    best = None
    for a in grid:
        for b in grid:
            for c in grid:
                for d in grid:
                    ev = ecm_pareto_eval(a, b, c, d)
                    if ev["elastin_wall_safety"] < 0.55:
                        continue
                    if ev["wound_healing_safety"] < 0.52:
                        continue
                    if ev["intervention_burden"] > 0.66:
                        continue
                    if best is None or ev["pareto_score"] > best["pareto_score"] + 1e-12:
                        best = ev
                    elif abs(ev["pareto_score"] - best["pareto_score"]) <= 1e-12:
                        key = (a, b, c, d)
                        bkey = (best["u_age_breaker"], best["u_tgfb_mod"], best["u_mmp_tune"], best["u_yap_inhib"])
                        if key < bkey:
                            best = ev
    if best is None:
        raise RuntimeError("no feasible ECM Pareto point")
    return best


# ===========================================================================
# Dispatch
# ===========================================================================

def run_organelle_niche_ecm_experiment(
    protocol: OrganelleNicheECMProtocol | str,
    seed: int = 42,
) -> dict[str, Any]:
    if isinstance(protocol, str):
        protocol = get_builtin_protocol(protocol)
    p = protocol
    rng = random.Random(seed)
    name = p.name
    if name == "lyso_vatpase_ph":
        rows = []
        for age in p.params["ages"]:
            for baf in p.params["baf"]:
                for tre in p.params["trehalose"]:
                    rec = simulate_lysosome_panel(float(age), float(baf), float(tre))
                    rec["seed_jitter"] = rng.random()
                    rows.append(rec)
        held = simulate_lysosome_panel(82.0, 0.0, 0.0, lipofuscin=1.05)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout": held, "params": dict(LYSO)}
    if name == "lyso_autophagy_flux":
        rows = []
        for age in p.params["ages"]:
            for rap in p.params["rapamycin"]:
                for baf in p.params["baf"]:
                    rec = autophagy_partition(float(age), float(rap), float(baf))
                    rec.update({"age": float(age), "rapamycin": float(rap), "baf": float(baf)})
                    rows.append(rec)
        held = autophagy_partition(70.0, rapamycin=0.85, baf=1.0)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout": held}
    if name == "lyso_tfeb_lipofuscin":
        untreated = simulate_tfeb_trajectory(years=float(p.params["years"]), dt=float(p.params["dt"]))
        rescue_early = simulate_tfeb_trajectory(tfeb_oe=0.90, start_oe_year=8.0)
        rescue_late = simulate_tfeb_trajectory(tfeb_oe=0.90, start_oe_year=32.0)
        return {
            "protocol": name,
            "seed": seed,
            "untreated": untreated,
            "rescue_early": rescue_early,
            "rescue_late": rescue_late,
            "tipping_fold": tfeb_tipping_fold(),
        }
    if name == "lyso_mam_calcium":
        rows = []
        for teth in p.params["tethering"]:
            for ip3 in p.params["ip3"]:
                rows.append(mam_calcium_upr(float(teth), float(ip3), 55.0))
        held = mam_calcium_upr(2.15, 0.85, 72.0)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout": held}
    if name == "lyso_storage_qc":
        return {"protocol": name, "seed": seed, "note": "QC plate generator lives in the suite builder"}
    if name == "lyso_pareto":
        return {"protocol": name, "seed": seed, "optimum": lyso_pareto_optimum()}
    if name == "stem_hsc_lineage":
        rows = []
        for age in p.params["ages"]:
            cdc42 = 0.70 + 0.012 * (age - 25.0)
            il1b = 0.20 + 0.010 * (age - 25.0)
            tnf = 0.16 + 0.008 * (age - 25.0)
            for casin in p.params["casin"]:
                rows.append(hsc_lineage(float(age), cdc42, il1b, tnf, casin=float(casin)))
        held = hsc_lineage(80.0, 1.36, 0.75, 0.60, casin=0.0)
        held_casin = hsc_lineage(80.0, 1.36, 0.75, 0.60, casin=0.70)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout": held, "heldout_casin": held_casin}
    if name == "stem_chip_competition":
        untreated = simulate_chip(years=float(p.params["years"]), dt=float(p.params["dt"]), seed=seed)
        treated = simulate_chip(
            years=float(p.params["years"]), dt=float(p.params["dt"]), anti_il1b=0.80, seed=seed
        )
        return {"protocol": name, "seed": seed, "untreated": untreated, "treated": treated}
    if name == "stem_isc_notum":
        rows = []
        for age in p.params["ages"]:
            for ko in p.params["notum_ko"]:
                rows.append(isc_notum(float(age), int(ko)))
        held = isc_notum(82.0, 1)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout": held}
    if name == "stem_musc_geroconversion":
        rows = []
        for cyc in range(1, int(p.params["cycles"]) + 1):
            for fgf in p.params["fgf2"]:
                for stiff in p.params["stiffness"]:
                    rows.append(musc_cycle(cyc, float(fgf), float(stiff)))
        exhaust = musc_exhaustion_cycle(1.0, 28.0)
        return {"protocol": name, "seed": seed, "rows": rows, "exhaustion_cycle": exhaust}
    if name == "stem_pareto":
        return {"protocol": name, "seed": seed, "optimum": stem_pareto_optimum()}
    if name == "ecm_crosslink":
        rows = []
        for age in p.params["ages"]:
            for hb in p.params["hba1c"]:
                rows.append(collagen_crosslinks(float(age), float(hb)))
        held = collagen_crosslinks(78.0, 8.6, lox=1.0, age_breaker=0.75)
        held_loxi = collagen_crosslinks(78.0, 8.6, lox=0.22, age_breaker=0.0)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout_breaker": held, "heldout_loxi": held_loxi}
    if name == "ecm_elastin":
        rows = []
        for age in p.params["ages"]:
            for strain in (0.08, 0.16, 0.24, 0.32):
                rows.append(wall_modulus(float(age), float(strain)))
        held = wall_modulus(88.0, 0.28)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout": held, "half_life_yr": ELASTIN_HALFLIFE_YR}
    if name == "ecm_fibrosis":
        return {
            "protocol": name,
            "seed": seed,
            "reversible": simulate_fibrosis(reversible=True),
            "irreversible": simulate_fibrosis(reversible=False),
            "pulse_recovery_sweep": fibrosis_pulse_recovery_sweep(),
            "lockin_kpa": fibrosis_lockin_kpa(),
        }
    if name == "ecm_yap_taz":
        rows = [yap_taz_loop(float(k), yap_inhib=0.0) for k in p.params["stiffness_kpa"]]
        inhibited = [yap_taz_loop(float(k), yap_inhib=0.70) for k in p.params["stiffness_kpa"]]
        return {
            "protocol": name,
            "seed": seed,
            "rows": rows,
            "inhibited": inhibited,
            "critical_kpa": yap_critical_stiffness(0.70),
        }
    if name == "ecm_multiorgan":
        rows = []
        for age in p.params["ages"]:
            rec = organ_ecm(float(age), hba1c=5.6 + 0.02 * (age - 30.0), inflam=0.12 + 0.008 * (age - 30.0))
            rows.append({"age": float(age), "organs": rec})
        held = organ_ecm(82.0, hba1c=8.2, inflam=0.55)
        return {"protocol": name, "seed": seed, "rows": rows, "heldout": held}
    if name == "ecm_pareto":
        return {"protocol": name, "seed": seed, "optimum": ecm_pareto_optimum()}
    raise ValueError(f"Unhandled protocol {name!r}")


def protocol_to_dict(protocol: OrganelleNicheECMProtocol) -> dict[str, Any]:
    d = asdict(protocol)
    return d
