"""Synthetic local balances. Rates are hypotheses in inverse model years."""

from dataclasses import asdict, dataclass
from typing import NamedTuple

from ..grader import _is_finite_number


@dataclass(frozen=True)
class Mechanisms:
    """Dimensionless multipliers for paired computational perturbations."""

    clearance: float = 1.0
    repair: float = 1.0
    secretion: float = 1.0
    bystander: float = 1.0
    circulation: float = 1.0
    regeneration: float = 1.0
    transient_support: float = 1.0
    autophagy: float = 1.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not _is_finite_number(value) or not 0 <= value <= 2:
                raise ValueError(f"{name} must be a finite multiplier in [0, 2]")


class Profile(NamedTuple):
    turnover: float
    energy: float
    immune_access: float
    renewal: float
    matrix: float


# Relative sensitivities, not measured differences in cell abundance.
PROFILES = {
    "cardiovascular": Profile(0.38, 0.88, 0.85, 0.43, 1.00),
    "neuro_brain": Profile(0.12, 1.00, 0.55, 0.23, 0.30),
    "immune_hematopoietic": Profile(0.93, 0.58, 1.00, 0.95, 0.29),
    "metabolic_hepatic": Profile(0.68, 0.90, 0.97, 0.94, 0.74),
    "renal": Profile(0.40, 0.91, 0.83, 0.45, 0.83),
    "pulmonary": Profile(0.55, 0.70, 0.80, 0.55, 0.98),
    "musculoskeletal": Profile(0.30, 0.85, 0.74, 0.57, 0.75),
    "gi_microbiome": Profile(1.00, 0.60, 0.90, 1.00, 0.45),
    "integumentary_sensory": Profile(0.72, 0.57, 0.79, 0.82, 0.91),
    "reproductive_germline": Profile(0.35, 0.66, 0.73, 0.32, 0.56),
}


class Tissue(NamedTuple):
    # Fractions of a fixed number of tissue sites. Only these five sum to one.
    functional: float
    stressed: float
    transient: float
    persistent: float
    vacant: float
    # Intensive indices of the local environment, not fractions of cells.
    dna_damage: float
    epigenetic_drift: float
    telomere_attrition: float
    mitochondrial_damage: float
    proteotoxic_stress: float
    autophagy: float
    stem_reserve: float
    matrix_damage: float
    sasp: float
    repair_signal: float
    nutrient_stress: float

    @property
    def capacity(self):
        occupied = (
            self.functional
            + 0.62 * self.stressed
            + 0.36 * self.transient
            + 0.16 * self.persistent
        )
        return (
            occupied
            * (1 - 0.26 * self.matrix_damage)
            * (1 - 0.16 * self.proteotoxic_stress)
        )


class Environment(NamedTuple):
    inflammation: float
    immune_clearance: float
    oxygen_deficit: float
    metabolic_stress: float
    nad_deficit: float
    mutation_load: float
    mitochondrial_load: float
    telomere_loss: float


def initial(profile, attrition, mutation):
    return Tissue(
        0.970,
        0.014,
        0.003,
        0.008,
        0.005,
        0.025 + 0.10 * mutation,
        0.02,
        attrition * (0.6 + 0.4 * profile.turnover),
        0.025 * profile.energy,
        0.022,
        0.94,
        0.98,
        0.025 * profile.matrix,
        0.025,
        0.01,
        0.07,
    )


def injure(t, fraction):
    """Move a fraction of functioning sites to stress and loss exactly once."""
    hit = t.functional * fraction
    return t._replace(
        functional=t.functional - hit,
        stressed=t.stressed + 0.7 * hit,
        vacant=t.vacant + 0.3 * hit,
    )


class Feedback(NamedTuple):
    """Two independent local memories. Neither occupies a tissue site."""

    immune_workload: float = 0.0
    replicative_stress: float = 0.0


def _demand(t):
    return 2.10 * t.transient + 0.46 * t.persistent


def feedback_rates(t, profile, state, replacement, mode):
    """Use the actual replacement flux, after all constraints on renewal."""
    w, r = state
    return Feedback(
        4 * _demand(t) * (1 - w) - 0.35 * w if mode in ("immune", "combined") else 0.0,
        (0.012 * profile.turnover + 0.8 * replacement) * (1 - r)
        - 0.06 * r * t.autophagy
        if mode in ("replication", "combined")
        else 0.0,
    )


def rates(
    t: Tissue,
    profile: Profile,
    env: Environment,
    local_strain,
    m: Mechanisms,
    *,
    workload=None,
    replication=0.0,
):
    """Return the local derivative and the instantaneous exchange ledger."""
    if (
        workload is not None
        and (not _is_finite_number(workload) or not 0 <= workload <= 1)
    ) or (not _is_finite_number(replication) or not 0 <= replication <= 1):
        raise ValueError("Feedback states must be finite indices in [0, 1]")
    inflammation = 0.62 * t.sasp + 0.38 * env.inflammation
    load = 0.5 * local_strain + 0.5 * env.oxygen_deficit * profile.energy
    damage = (
        0.28 * t.dna_damage
        + 0.18 * t.telomere_attrition
        + 0.13 * t.epigenetic_drift
        + 0.22 * t.mitochondrial_damage
        + 0.19 * t.proteotoxic_stress
    )
    # None selects the original clearance rule. Zero workload still allows
    # immediate competition between the two pools for the same capacity.
    divisor = (
        1 + 2 * t.persistent
        if workload is None
        else (1 + 8 * _demand(t)) / (1 - 0.6 * workload)
    )
    clearance = profile.immune_access * env.immune_clearance / divisor
    # Temporary stress can resolve. Arrested sites can only persist or be
    # cleared. Clearance leaves vacancies that require separate regeneration.
    stress = t.functional * (0.009 + 0.062 * damage + 0.042 * load)
    bystander = t.functional * 0.048 * m.bystander * inflammation
    repair = t.stressed * 0.94 * m.repair * (1 - 0.65 * damage) * (1 - 0.4 * load)
    arrest = t.stressed * (
        0.11 + 0.38 * damage + 0.12 * inflammation + 0.12 * replication
    )
    death = t.stressed * (0.024 + 0.09 * damage)
    persist = t.transient * (0.14 + 0.52 * damage + 0.30 * inflammation)
    clear_t = t.transient * (0.55 + 2.10 * clearance)
    clear_p = t.persistent * (0.016 + 0.46 * clearance)
    replace = (
        t.vacant
        * 1.20
        * profile.renewal
        * m.regeneration
        * t.stem_reserve
        * (1 + m.transient_support * t.repair_signal)
        * (1 - 0.68 * t.matrix_damage)
        * (1 - 0.65 * replication)
    )
    fluxes = {
        "stress": stress,
        "bystander": bystander,
        "repair": repair,
        "arrest": arrest,
        "death": death,
        "persistence": persist,
        "clear_transient": clear_t,
        "clear_persistent": clear_p,
        "replacement": replace,
    }

    # Damage and maintenance are distinct state variables. Gain and loss
    # both vanish at the appropriate boundary of the unit interval.
    def balance(value, gain, loss):
        return gain * (1 - value) - loss * value

    dna = balance(
        t.dna_damage,
        0.002
        + 0.006 * profile.turnover
        + 0.019 * t.mitochondrial_damage
        + 0.013 * env.mutation_load
        + 0.009 * inflammation
        + 0.016 * load
        + 0.025 * replication,
        0.088 * m.repair * (1 - 0.62 * env.nad_deficit),
    )
    drift = balance(
        t.epigenetic_drift,
        0.002 + 0.011 * t.dna_damage + 0.005 * inflammation,
        0.007 * m.repair * t.autophagy,
    )
    telomere = (1 - t.telomere_attrition) * (
        0.002
        + 0.007 * profile.turnover
        + 0.005 * env.telomere_loss
        + 0.046 * replace
        + 0.005 * inflammation
        + 0.01 * replication
    )
    mito = balance(
        t.mitochondrial_damage,
        0.003
        + profile.energy * (0.008 + 0.024 * load + 0.018 * env.mitochondrial_load)
        + 0.012 * t.dna_damage,
        0.080 * t.autophagy * (1 - 0.48 * env.nad_deficit),
    )
    protein = balance(
        t.proteotoxic_stress,
        0.005
        + 0.014 * t.epigenetic_drift
        + 0.030 * t.mitochondrial_damage
        + 0.018 * t.nutrient_stress,
        0.120 * t.autophagy,
    )
    autophagy = balance(
        t.autophagy,
        0.058 * m.autophagy * (1 - 0.7 * t.nutrient_stress),
        0.005
        + 0.036 * t.proteotoxic_stress
        + 0.030 * env.nad_deficit
        + 0.024 * inflammation,
    )
    stem = balance(
        t.stem_reserve,
        0.014 * profile.renewal * m.regeneration,
        0.002
        + 0.21 * replace
        + 0.011 * t.telomere_attrition
        + 0.016 * inflammation
        + 0.009 * damage
        + 0.012 * replication,
    )
    matrix = balance(
        t.matrix_damage,
        profile.matrix
        * (0.003 + 0.028 * inflammation + 0.028 * t.persistent + 0.014 * load),
        0.037 * t.stem_reserve * m.repair,
    )
    sasp = balance(
        t.sasp,
        m.secretion * (4.8 * t.persistent + 0.38 * t.transient) * (1 + t.dna_damage),
        1.15,
    )
    support = balance(t.repair_signal, 9 * t.transient, 1.6)
    nutrient = balance(
        t.nutrient_stress,
        0.08 * env.metabolic_stress + 0.032 * t.mitochondrial_damage,
        0.11 * t.autophagy,
    )
    return Tissue(
        replace + repair - stress - bystander,
        stress + bystander - repair - arrest - death,
        arrest - clear_t - persist,
        persist - clear_p,
        clear_t + clear_p + death - replace,
        dna,
        drift,
        telomere,
        mito,
        protein,
        autophagy,
        stem,
        matrix,
        sasp,
        support,
        nutrient,
    ), fluxes
