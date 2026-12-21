"""Cross-axis Coupled Telomere x Polymerase Whole-Organism Aging Engine.

Bridges BioTwinBench L0 molecular machinery (`telomere_engine` + `polymerase_engine`)
to L5/L6 multi-organ healthspan and safety constraints under combinatorial interventions:
  - Pulsed vs variance-clamped TERT activation (oncogenic ceiling + STC shock cliff)
  - Shared 8-oxo-dGTP sanitization (MTH1) acting on BOTH telomere shortening & PolG/BER
  - Narrow-window PARP1 inhibition (NAD+ rescue vs PARP-trapping DSB toxicity)
  - Aging RNAP II braking (neuronal splicing fidelity vs HSC R-loop cytopenia +/- RNaseH1)
Pure Python 3 stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CoupledAgingRegimen:
    """Multi-target combinatorial intervention vector across telomere & polymerase axes."""

    name: str = "baseline_untreated"
    u_tert_pulse: float = 0.0    # [0, 1] periodic modRNA-TERT duty cycle
    u_clamp: int = 0             # 0 = dispersion-preserving pulse, 1 = shortest-end variance clamp
    u_mth1: float = 0.0          # [0, 1] 8-oxo-dGTP pool sanitization (cross-axis Telo + Pol)
    u_parpi_uM: float = 0.0      # [0, 2.0] PARP1 inhibitor concentration (uM)
    u_rnap_brake: float = 0.0    # [0, 1] RNAP II velocity slowdown (0 -> 2.8 kb/min, 1 -> 1.3 kb/min)
    u_rnaseh1: int = 0           # 0 = absent, 1 = RNaseH1 co-expression (clears HSC R-loops)
    shock_kb: float = 0.0        # Acute inflammatory telomere burst shock amplitude (kb)


def evaluate_coupled_regimen(reg: CoupledAgingRegimen) -> dict[str, Any]:
    """Deterministic multi-organ physiological evaluation coupling telomere & polymerase axes.

    All outputs are dimensionless normalized physiological indices (0..1) or hazard rates,
    representing a mathematical-model-property of the coupled synthetic engine.
    """
    ut = max(0.0, min(1.0, float(reg.u_tert_pulse)))
    uc = 1 if reg.u_clamp else 0
    um = max(0.0, min(1.0, float(reg.u_mth1)))
    up = max(0.0, min(2.0, float(reg.u_parpi_uM)))
    ur = max(0.0, min(1.0, float(reg.u_rnap_brake)))
    rh = 1 if reg.u_rnaseh1 else 0
    sh = max(0.0, float(reg.shock_kb))

    # 1. Cross-axis 8-oxo-dGTP oxidative load (couples telomere erosion + BER/mtDNA load)
    ox_load = 1.0 - 0.55 * um

    # 2. Telomere axis: tissue reserve, oncogenic hazard, and STC acute shock survival
    # Clamping lowers baseline cancer hazard slightly (-0.012) while crushing dispersion -> STC cliff at shock ~1.45 kb
    cancer_hazard = 0.032 + 0.088 * (ut ** 1.35) - 0.010 * um * ut - 0.012 * uc * ut
    # Basal telomere renewal benefit (diminishing returns + MTH1 synergy on RAP)
    telo_reserve = 0.42 + 0.34 * (ut / (0.35 + ut)) * (1.0 + 0.18 * um) - 0.09 * ox_load
    if uc == 1:
        # Synchronized Tissue Collapse (STC): tight dispersion cliff centered at 1.42 kb
        cliff_center = 1.38 + 0.22 * ut * (1.0 - 0.25 * ox_load)
        shock_surv = 1.0 / (1.0 + math.exp(18.0 * (sh - cliff_center)))
    else:
        # Dispersion-preserving pulse degrades smoothly under acute inflammatory shock
        half_shock = 1.72 + 0.48 * ut + 0.24 * um
        shock_surv = 1.0 / (1.0 + math.exp(3.4 * (sh - half_shock)))

    # 3. Polymerase BER-PARP1-NAD+ axis (narrow-window interior optimum in u_parpi_uM)
    ssb_load = 0.72 * ox_load
    parp_drain = ssb_load / (1.0 + up / 0.22)
    nad_level = max(0.05, min(1.0, 0.96 - 0.62 * parp_drain))
    parp_trap_dsb = 0.58 * ssb_load * (up ** 1.8) / (0.65 ** 1.8 + up ** 1.8)
    ber_viability = math.exp(-0.95 * (1.0 - nad_level) ** 1.4 - 1.35 * parp_trap_dsb)

    # 4. RNAP II aging velocity (2.8 -> 1.3 kb/min) x Neuron vs HSC R-loop trade-off
    v_pol2 = 2.8 - 1.5 * ur
    splice_err = 0.10 * ((v_pol2 / 2.0) ** 2.6)
    rloop_raw = 0.14 * ((2.0 / v_pol2) ** 3.2)
    rloop_eff = rloop_raw * (0.28 if rh == 1 else 1.0)
    neuron_integrity = max(0.05, min(1.0, math.exp(-1.15 * splice_err - 0.32 * (1.0 - nad_level))))
    hsc_survival = max(0.05, min(1.0, math.exp(-0.62 * rloop_eff - 0.48 * parp_trap_dsb - 0.22 * (1.0 - telo_reserve))))

    # 5. Composite whole-organism healthspan index (geometric coupling across all 4 axes)
    # Penalizes unbuffered shock failure as well as baseline cellular/organ decline
    composite_healthspan = (
        0.30 * max(0.0, min(1.0, telo_reserve))
        + 0.25 * ber_viability
        + 0.25 * neuron_integrity
        + 0.20 * hsc_survival
    ) * (0.55 + 0.45 * shock_surv)

    return {
        "regimen": reg.name,
        "v_pol2_kb_min": round(v_pol2, 6),
        "nad_level": round(nad_level, 6),
        "telo_reserve": round(telo_reserve, 6),
        "ber_viability": round(ber_viability, 6),
        "cancer_hazard": round(cancer_hazard, 6),
        "hsc_survival": round(hsc_survival, 6),
        "neuron_integrity": round(neuron_integrity, 6),
        "shock_survival": round(shock_surv, 6),
        "composite_healthspan": round(composite_healthspan, 6),
    }


def optimize_coupled_regimen(
    shock_kb: float = 1.60,
    max_cancer_hazard: float = 0.080,
    min_hsc_survival: float = 0.72,
    min_shock_survival: float = 0.65,
    max_burden: float = 1.65,
) -> dict[str, Any]:
    """Deterministic multi-stage grid + coordinate refinement for constrained Pareto optimum."""
    best: dict[str, Any] | None = None
    best_score = -1.0

    def burden(ut: float, um: float, up: float, ur: float) -> float:
        return ut + 0.50 * um + 0.30 * up + 0.80 * ur

    # Coarse grid over feasible space (including both u_clamp=0/1 and u_rnaseh1=0/1)
    for uc in (0, 1):
        for rh in (0, 1):
            for i_t in range(21):
                ut = i_t / 20.0
                for i_m in range(11):
                    um = i_m / 10.0
                    for i_p in range(17):
                        up = i_p * 0.1
                        for i_r in range(11):
                            ur = i_r / 10.0
                            if burden(ut, um, up, ur) > max_burden + 1e-9:
                                continue
                            out = evaluate_coupled_regimen(
                                CoupledAgingRegimen("opt", ut, uc, um, up, ur, rh, shock_kb)
                            )
                            if (
                                out["cancer_hazard"] <= max_cancer_hazard + 1e-9
                                and out["hsc_survival"] >= min_hsc_survival - 1e-9
                                and out["shock_survival"] >= min_shock_survival - 1e-9
                            ):
                                if out["composite_healthspan"] > best_score:
                                    best_score = out["composite_healthspan"]
                                    best = {"ut": ut, "uc": uc, "um": um, "up": up, "ur": ur, "rh": rh, **out}

    assert best is not None
    # Coordinate local refinement around best discrete choice
    uc, rh = best["uc"], best["rh"]
    ut, um, up, ur = best["ut"], best["um"], best["up"], best["ur"]
    for step in (0.04, 0.015, 0.005, 0.001):
        improved = True
        while improved:
            improved = False
            for du in (
                (step, 0, 0, 0), (-step, 0, 0, 0),
                (0, step, 0, 0), (0, -step, 0, 0),
                (0, 0, step, 0), (0, 0, -step, 0),
                (0, 0, 0, step), (0, 0, 0, -step),
                (step, 0, 0, -step), (-step, 0, 0, step),
                (0, step, -step, 0), (0, -step, step, 0),
                (step, -step, 0, 0), (-step, step, 0, 0),
                (0, 0, step, -step), (0, 0, -step, step),
            ):
                nt = max(0.0, min(1.0, ut + du[0]))
                nm = max(0.0, min(1.0, um + du[1]))
                np_ = max(0.0, min(2.0, up + du[2]))
                nr = max(0.0, min(1.0, ur + du[3]))
                if burden(nt, nm, np_, nr) > max_burden + 1e-9:
                    continue
                out = evaluate_coupled_regimen(CoupledAgingRegimen("opt", nt, uc, nm, np_, nr, rh, shock_kb))
                if (
                    out["cancer_hazard"] <= max_cancer_hazard + 1e-9
                    and out["hsc_survival"] >= min_hsc_survival - 1e-9
                    and out["shock_survival"] >= min_shock_survival - 1e-9
                    and out["composite_healthspan"] > best_score + 1e-9
                ):
                    ut, um, up, ur = nt, nm, np_, nr
                    best_score = out["composite_healthspan"]
                    best = {"ut": ut, "uc": uc, "um": um, "up": up, "ur": ur, "rh": rh, **out}
                    improved = True
    best["burden"] = round(burden(ut, um, up, ur), 6)
    return best
