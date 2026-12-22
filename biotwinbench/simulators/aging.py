"""Coupled synthetic tissue and organ dynamics for paired aging experiments."""

from dataclasses import asdict
from math import isfinite
from statistics import fmean

from ..grader import _is_finite_number
from . import human_body_engine as body
from . import lifecourse
from .tissue_aging import (
    PROFILES,
    Environment,
    Feedback,
    Mechanisms,
    Tissue,
    feedback_rates,
    initial,
    injure,
    rates,
)

FEEDBACK_MODES = ("original", "immune", "replication", "combined")
SCENARIOS = {
    "baseline": Mechanisms(),
    "local_injury": Mechanisms(),
    "faster_clearance": Mechanisms(clearance=1.7),
    "faster_clearance_limited_renewal": Mechanisms(clearance=1.7, regeneration=0.35),
    "impaired_clearance": Mechanisms(clearance=0.35),
    "impaired_repair": Mechanisms(repair=0.45),
    "impaired_regeneration": Mechanisms(regeneration=0.35),
    "impaired_autophagy": Mechanisms(autophagy=0.35),
    "reduced_secretory_signaling": Mechanisms(secretion=0.35),
    "no_bystander": Mechanisms(bystander=0),
    "no_circulating_sasp": Mechanisms(circulation=0),
    "no_transient_support": Mechanisms(transient_support=0),
}
SCOPE = "Synthetic tissue-site balances and organ proxies. No individual, clinical or treatment inference."
_PROTOCOL = body.HumanBodyProtocol()
_SIGNAL = body._IDX["senescent_load"]
_WIDTH = len(Tissue._fields)
_OFFSETS = {
    name: len(body._IDX) + i * _WIDTH for i, name in enumerate(body.ORGAN_NAMES)
}
_TARGETS = {
    "cardiovascular": "lv_stiffness",
    "neuro_brain": "synaptic_reserve",
    "immune_hematopoietic": "hsc_reserve",
    "metabolic_hepatic": "lsec_integrity",
    "renal": "nephron_reserve",
    "pulmonary": "aec2_telo_reserve",
    "musculoskeletal": "lean_mass_kg",
    "gi_microbiome": "crypt_integrity",
    "integumentary_sensory": "sensory_ecm_state",
    "reproductive_germline": "follicle_reserve",
}


def _start(seed, arm):
    development = [
        {"age": age, **lifecourse.adult_reserves(state)}
        for age, state in enumerate(
            lifecourse.childhood(lifecourse.birth_pair(seed)[arm])
        )
    ]
    y = body._initial_state(_PROTOCOL)
    for key, value in development[-1].items():
        if key != "age":
            y[body._IDX[key]] = value
    for name in _OFFSETS:
        y.extend(
            initial(
                PROFILES[name],
                development[-1]["telo_attrition"],
                development[-1]["somatic_mut"],
            )
        )
    # The developmental ledger supplies no turnover equilibrium. Relax only
    # site occupancy and fast signals at the fixed age-20 slow state. Otherwise
    # arbitrary starting fractions produce a long artificial early decline.
    fast = [_SIGNAL] + [
        i + offset
        for i in _OFFSETS.values()
        for offset in (
            *range(5),
            Tissue._fields.index("sasp"),
            Tissue._fields.index("repair_signal"),
        )
    ]
    for _ in range(1000):
        dy = _stage(20, y, SCENARIOS["baseline"])
        if max(abs(dy[i]) for i in fast) < 1e-10:
            return development, y
        for i in fast:
            y[i] += 0.25 * dy[i]
    raise ArithmeticError("Age-20 site and signal balance did not settle")


def _stage(age, y, m, *, snapshot=False, feedback="original", ledger_organ=None):
    # Only the evaluation uses the impaired readouts. Applying a multiplier
    # directly to the integrated state would make damage depend on step size.
    effective = y[: len(body._IDX)]
    tissues = {}
    for name, i in _OFFSETS.items():
        t = tissues[name] = Tissue(*y[i : i + _WIDTH])
        idx = body._IDX[_TARGETS[name]]
        if name == "cardiovascular":
            effective[idx] += 0.30 * (1 - t.capacity)
        else:
            effective[idx] *= 1 - 0.75 * (1 - t.capacity)
    ev = body._evaluate_physiology(age, effective, _PROTOCOL)
    organs, drivers = ev["organs"], ev["drivers"]
    persistent = fmean(t.persistent for t in tissues.values())
    immune = organs["immune_hematopoietic"]["senescent_clearance_rate"]
    env = Environment(
        inflammation=effective[_SIGNAL],
        immune_clearance=min(1, m.clearance * immune / (1 + persistent)),
        oxygen_deficit=max(0, 1 - ev["o2_delivery_frac"]),
        metabolic_stress=max(0, 1 - organs["metabolic_hepatic"]["insulin_sens"]),
        nad_deficit=1 - drivers["nad_pool"],
        mutation_load=drivers["somatic_mutation_load"]
        / (1 + drivers["somatic_mutation_load"]),
        mitochondrial_load=drivers["mtdna_del_load"],
        telomere_loss=drivers["telomere_attrition"],
    )
    if snapshot:
        records = {}
    else:
        dy = body._rhs(age, y[: len(body._IDX)], _PROTOCOL, physiology=ev)
        # Replace the old one-pool equation. Its slot carries inflammation only.
        incoming = (
            1.4 * m.circulation * fmean(t.sasp for t in tissues.values())
            + 0.24 * ev["lps_spillover"]
        )
        dy[_SIGNAL] = (
            incoming * (1 - env.inflammation)
            - (0.48 + 0.65 * env.immune_clearance) * env.inflammation
        )
    # Extra states follow the original vector. Each RK stage reads its own
    # intermediate state, including any change in replacement or clearance.
    extra = []
    if ledger_organ is not None and ledger_organ not in _OFFSETS:
        raise ValueError("Unknown ledger organ")
    start = len(body._IDX) + len(tissues) * _WIDTH
    for index, (name, t) in enumerate(tissues.items()):
        reserve = organs[name]["reserve"]
        if feedback == "original":
            derivative, fluxes = rates(t, PROFILES[name], env, 1 - reserve, m)
        else:
            i = start + index * len(Feedback._fields)
            state = Feedback(y[i], y[i + 1])
            derivative, fluxes = rates(
                t,
                PROFILES[name],
                env,
                1 - reserve,
                m,
                workload=state.immune_workload
                if feedback in ("immune", "combined")
                else None,
                replication=state.replicative_stress,
            )
            extra.extend(
                feedback_rates(
                    t, PROFILES[name], state, fluxes["replacement"], feedback
                )
            )
        if name == ledger_organ:
            # Three passive quadratures. These never enter the tissue dynamics.
            ledger = (
                fluxes["arrest"],
                fluxes["clear_transient"] + fluxes["clear_persistent"],
                fluxes["replacement"],
            )
        if snapshot:
            records[name] = {
                **t._asdict(),
                "capacity": t.capacity,
                "reserve": reserve,
                "inflammatory_signal": 0.62 * t.sasp + 0.38 * env.inflammation,
                "fluxes": fluxes,
                **(state._asdict() if feedback != "original" else {}),
            }
        else:
            dy.extend(derivative)
    if not snapshot:
        dy.extend(extra)
        if ledger_organ is not None:
            dy.extend(ledger)
        return dy
    return {
        "age": age,
        "tissues": records,
        "organs": organs,
        "drivers": {k: v for k, v in drivers.items() if k != "senescent_load"},
        "systemic": {
            **env._asdict(),
            "mean_persistent": persistent,
            "mean_transient": fmean(t.transient for t in tissues.values()),
            "mean_vacant": fmean(t.vacant for t in tissues.values()),
            "gut_spillover": ev["lps_spillover"],
        },
    }


def _step(age, y, dt, m, feedback="original", *, ledger_organ=None):
    def rhs(time, state):
        return _stage(time, state, m, feedback=feedback, ledger_organ=ledger_organ)

    def advance(dy, h):
        # The inherited structural bounds cover the first 22 coordinates only.
        stage = [x + h * dx for x, dx in zip(y, dy, strict=True)]
        if not all(map(isfinite, stage)):
            raise ArithmeticError("Nonfinite coupled state")
        return body._clamp_state(stage)

    a = rhs(age, y)
    b = rhs(age + dt / 2, advance(a, dt / 2))
    c = rhs(age + dt / 2, advance(b, dt / 2))
    d = rhs(age + dt, advance(c, dt))
    return advance(
        (w + 2 * x + 2 * z + v for w, x, z, v in zip(a, b, c, d, strict=True)), dt / 6
    )


def _check(y):
    if not all(map(isfinite, y[: len(body._IDX)])) or body._clamp_state(y) != y:
        raise ArithmeticError("Invalid body state")
    if not all(0 <= x <= 1 for x in y[len(body._IDX) :]):
        raise ArithmeticError("Tissue state outside [0,1]")
    error = max(abs(sum(y[i : i + 5]) - 1) for i in _OFFSETS.values())
    if error > 1e-10:
        raise ArithmeticError("Tissue sites were lost or created")
    return error


def simulate(
    scenario="baseline",
    *,
    seed=42,
    arm="original",
    end_age=100,
    steps_per_year=12,
    change_age=50,
    mechanisms=None,
    feedback="original",
    injury_organ=None,
    injury_age=50,
    injury_fraction=0.15,
):
    """Integrate ages 20..end_age. Events precede that birthday's readout."""
    if feedback not in FEEDBACK_MODES:
        raise ValueError(f"Expected feedback in {FEEDBACK_MODES}")
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        raise ValueError(
            f"Unknown aging scenario {scenario!r}. Choose from {', '.join(SCENARIOS)}"
        )
    if type(seed) is not int or seed < 0 or arm not in ("original", "reciprocal"):
        raise ValueError(
            "Expected a nonnegative integer seed and original or reciprocal arm"
        )
    if type(steps_per_year) is not int or steps_per_year not in (6, 12, 24, 48):
        raise ValueError("Expected 6, 12, 24 or 48 steps per year")
    if any(
        type(a) is not int or not 20 <= a <= 115
        for a in (end_age, change_age, injury_age)
    ):
        raise ValueError("Expected integer ages between 20 and 115")
    if mechanisms is not None and (
        not isinstance(mechanisms, Mechanisms) or scenario != "baseline"
    ):
        raise ValueError("Custom Mechanisms require the baseline scenario")
    if not _is_finite_number(injury_fraction) or not 0 <= injury_fraction <= 1:
        raise ValueError("Injury fraction must be finite and in [0,1]")
    if scenario == "local_injury" and injury_organ is None:
        injury_organ = "integumentary_sensory"
    injury = None
    if injury_organ is not None:
        if not isinstance(injury_organ, str) or injury_organ not in PROFILES:
            raise ValueError("Unknown injury organ")
        if injury_age > end_age:
            raise ValueError(
                f"Injury at age {injury_age} falls after end age {end_age}"
            )
        injury = {"organ": injury_organ, "age": injury_age, "fraction": injury_fraction}

    settings = mechanisms or SCENARIOS[scenario]
    if settings != SCENARIOS["baseline"] and change_age > end_age:
        raise ValueError(
            f"Mechanism change at age {change_age} falls after end age {end_age}"
        )
    if scenario == "baseline" and injury:
        scenario = "local_injury"
    development, y = _start(seed, arm)
    if feedback != "original":
        y.extend(Feedback() * len(_OFFSETS))
    rows = []
    peak = 0.0
    for age in range(20, end_age + 1):
        # Hold controls fixed for every stage of each interval, including
        # its endpoint. Tomorrow's settings cannot affect today's trajectory.
        m = settings if age >= change_age else SCENARIOS["baseline"]
        if injury and age == injury_age:
            i = _OFFSETS[injury_organ]
            y[i : i + _WIDTH] = injure(Tissue(*y[i : i + _WIDTH]), injury_fraction)
        peak = max(peak, _check(y))
        rows.append(_stage(age, y, m, snapshot=True, feedback=feedback))
        if age < end_age:
            for k in range(steps_per_year):
                y = _step(age + k / steps_per_year, y, 1 / steps_per_year, m, feedback)
                peak = max(peak, _check(y))
    return {
        "scenario": "custom" if mechanisms is not None else scenario,
        "scope": SCOPE,
        **({"feedback": feedback} if feedback != "original" else {}),
        "seed": seed,
        "arm": arm,
        "steps_per_year": steps_per_year,
        "change_age": change_age,
        "mechanisms": asdict(settings),
        "injury": injury,
        "development": development,
        "trajectory": rows,
        "peak_conservation_error": peak,
    }


def summary(run):
    """Keep final tissue differences visible in compact CLI output."""
    result = {k: v for k, v in run.items() if k not in ("development", "trajectory")}
    row = run["trajectory"][-1]
    result.update(
        age=row["age"],
        systemic=row["systemic"],
        tissues={
            organ: {
                k: t[k]
                for k in (
                    "functional",
                    "transient",
                    "persistent",
                    "vacant",
                    "capacity",
                    "reserve",
                )
            }
            for organ, t in row["tissues"].items()
        },
    )
    if "feedback" in run:
        for name, t in row["tissues"].items():
            result["tissues"][name].update({k: t[k] for k in Feedback._fields})
    return result
