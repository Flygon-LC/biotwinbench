"""Synthetic bridge from reciprocal developmental ledgers to adult state at age 20.

All conversions below are explicit modeling assumptions for numerical tests.
They have no fitted physiological or individual predictive interpretation.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from statistics import fmean

from .development_engine import run_development_experiment
from .polymerase_engine import simulate_dntp_mmr_mutation_rate
from .telomere_engine import chromosome_arm_offsets_kb


@dataclass(frozen=True)
class Endowment:
    nephron: float
    ends: tuple[float, ...]
    mosaic: float
    follicle: float
    imprint: float

    def __post_init__(self):
        if len(self.ends) != 92 or any(not isfinite(x) or x < 0 for x in self.ends):
            raise ValueError("Expected 92 finite, nonnegative ends")
        if not all(0 <= x <= 1 for x in (self.nephron, self.mosaic, self.follicle, self.imprint)):
            raise ValueError("Birth reserves and fractions must be in [0,1]")


def birth_pair(seed):
    arms = run_development_experiment("inheritance_to_birth", seed)["result"]
    return endowments(arms)


def endowments(arms):
    """Map the actual prenatal outputs into both childhood initial conditions."""
    escape = simulate_dntp_mmr_mutation_rate()["escape_fraction"]
    out = {}
    for name, arm in arms.items():
        supply = min(1.0, arm["mean_mass"]/3100)
        imprint = arm["imprinted_output"]/2
        ends = tuple(k*supply + 0.4*imprint for k in chromosome_arm_offsets_kb())
        out[name] = Endowment(
            supply, ends, escape*(2-imprint), 0.6*supply+0.4*imprint, imprint
        )
    return out


def childhood(birth, catchup=0.08, loss=0.045, *, growth_weights=None):
    """Annual update. The next year's cost depends on current reserve and current short ends."""
    if not (0 <= catchup <= 0.2 and 0 <= loss <= 0.1):
        raise ValueError("Invalid synthetic growth or attrition coefficient")
    weights = (1.0,) * 20 if growth_weights is None else tuple(growth_weights)
    if len(weights) != 20 or not all(0 <= w <= 5 for w in weights):
        raise ValueError("Expected 20 annual growth weights in [0,5]")
    state = birth
    yield state
    for weight in weights:
        short = sum(x < 5 for x in state.ends)/92
        growth = (1-state.nephron)*catchup*weight
        cost = loss*(1 + 25*growth + short)
        state = Endowment(
            state.nephron + growth,
            tuple(max(0, k-cost*(1+0.05*(i % 3))) for i, k in enumerate(state.ends)),
            state.mosaic + (1-state.mosaic)*0.02*(growth+short),
            state.follicle*(1-0.004-0.03*short),
            state.imprint,
        )
        yield state


def adult_reserves(state):
    attrition = min(1.0, max(0.0, 1-fmean(sorted(state.ends)[:5])/6.5))
    return {
        "nephron_reserve": state.nephron, "telo_attrition": attrition,
        "aec2_telo_reserve": 1-0.65*attrition,
        "somatic_mut": 0.04+state.mosaic, "follicle_reserve": state.follicle,
        "nad_pool": 0.90+0.1*state.imprint,
    }


def simulate(seed=42, protocol="wildtype_human_aging"):
    from .human_body_engine import run_human_body_experiment

    result = {}
    for name, birth in birth_pair(seed).items():
        history = list(childhood(birth))
        result[name] = {
            "birth": asdict(birth),
            "childhood": [adult_reserves(s) for s in history],
            "adult": run_human_body_experiment(protocol, seed, age20=history[-1]),
        }
    return result
