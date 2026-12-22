"""Developmental initial conditions and selection bias in the synthetic adult engine."""

import random
from dataclasses import asdict
from statistics import fmean

from . import Case
from ..simulators.human_body_engine import HumanBodyProtocol, run_human_body_experiment
from ..simulators.lifecourse import birth_pair, childhood

LAYER = "L5_cross_organ_coupling"


def _record(state):
    return dict(nephron=state.nephron, mosaic=state.mosaic, follicle=state.follicle,
                mean_end=fmean(state.ends), lower_five=fmean(sorted(state.ends)[:5]),
                short=sum(x < 5 for x in state.ends))


def _bridge(pair, rng):
    catchup = rng.uniform(0.05, 0.13)
    loss = rng.uniform(0.038, 0.065)
    hist = list(childhood(pair["original"], catchup, loss))
    visible = [_record(s) for s in hist[:7]]
    target = list(childhood(pair["reciprocal"], catchup, loss))[-1]
    values = dict(**_record(target), growth_rate=catchup, loss_rate=loss)
    # Infer both rates using only the first observed transition. Replay by cumulative cost.
    a, b = visible[:2]
    rate = (b["nephron"]-a["nephron"])/(1-a["nephron"])
    factors = [1+0.05*(i % 3) for i in range(92)]
    base = (a["mean_end"]-b["mean_end"])/fmean(factors)/(1+25*(b["nephron"]-a["nephron"])+a["short"]/92)
    initial = pair["reciprocal"]
    cost, remaining, follicle = 0, 1-initial.mosaic, initial.follicle
    for year in range(20):
        short = sum(x < 5+cost*w for x, w in zip(initial.ends, factors))/92
        growth = (1-initial.nephron)*(1-rate)**year * rate
        cost += base*(1+25*growth+short)
        remaining *= 1-0.02*(growth+short)
        follicle *= 0.996-0.03*short
    ends = [max(0, k-cost*w) for k, w in zip(initial.ends, factors)]
    recovered = dict(growth_rate=rate, loss_rate=base, nephron=1-(1-initial.nephron)*(1-rate)**20,
                     mean_end=fmean(ends), lower_five=fmean(sorted(ends)[:5]),
                     short=sum(k < 5 for k in ends), mosaic=1-remaining, follicle=follicle)
    return Case(
        "life_x1", LAYER,
        "The two reciprocal histories share hidden annual growth and loss rates. Infer them "
        "from the original series (ages 0 through 6). Forecast the reciprocal arm at age 20. "
        "At each start count short ends strictly below 5 and let s be that count divided by 92. "
        "Add growth_rate times the unfilled nephron fraction to nephron, calling this gain g. "
        "Subtract loss_rate times (1+25g+s) times (1+0.05 times index modulo three, i.e. weights "
        "1,1.05,1.10 cycling from the first end) from each end, flooring at zero. "
        "Add 0.02(g+s) times the unmosaicked fraction to mosaic. Multiply follicle by 0.996-0.03s. "
        "All updates are simultaneous. lower_five is the mean of the five shortest ends, short is a count.",
        {"original": visible, "reciprocal_birth": asdict(initial)}, values,
        {k: 0 if k == "short" else 1e-7 for k in values}, recovered, _record(hist[-1]),
        [([age], row) for age, row in enumerate(visible)], [20],
    )


def _collider(pair, rng, seed):
    # Outcomes come from real executions of the synthetic engine, not hand-labelled classes.
    w = rng.uniform(0.32, 0.66)
    rows = []
    for x, birth in enumerate(pair.values()):
        state = list(childhood(birth))[-1]
        for z in (0, 1):
            protocol = HumanBodyProtocol(dt_years=1, baseline_stiffness_boost=z*0.9, end_age=80)
            snap = run_human_body_experiment(protocol, seed, age20=state)["age_80_snapshot"]
            rows.append(dict(x=x, z=z, selection=[0.03, 0.80, 0.75, 0.99][2*x+z],
                             risk=1-snap["survival"], raas=snap["organs"]["renal"]["raas_tone"]))
    def contrast(t):
        def selected(x, key):
            a, b = rows[2*x:2*x+2]
            p = (1-w)*a["selection"]**t
            q = w*b["selection"]**t
            return (p*a[key]+q*b[key])/(p+q)
        return {key: selected(1, key)-selected(0, key) for key in ("risk", "raas")}
    t = rng.uniform(1.5, 2.5)
    values = contrast(t)
    values.update({f"population_{k}": v for k, v in contrast(0).items()})
    values["bias"] = values["risk"]-values["population_risk"]
    # Reconstruct from the released cell masses in the selected register.
    for row in rows:
        row["mass"] = (w if row["z"] else 1-w)*row["selection"]/2
    def reweight(x, power, key):
        group = [r for r in rows if r["x"] == x]
        weights = [r["mass"]*r["selection"]**(power-1) for r in group]
        return sum(a*b[key] for a, b in zip(weights, group))/sum(weights)
    recovered = {}
    for prefix, power in (("", t), ("population_", 0)):
        for key in ("risk", "raas"):
            recovered[prefix+key] = reweight(1, power, key)-reweight(0, power, key)
    recovered["bias"] = recovered["risk"]-recovered["population_risk"]
    train = [([i/5], contrast(i/5)) for i in range(1, 7)]
    return Case(
        "life_x2", "L6_physics_epistemic_guardrails",
        "In a synthetic population reciprocal history X and stiffness Z are independent. "
        "A low-mass registry samples on both (a collider). Rows give unnormalized observed mass "
        "after selection at power one, inclusion probability selection, and fixed cell outcomes "
        "from an age-80 simulation. At power t inclusion is selection raised to t. "
        "Reconstruct X=1 minus X=0 contrasts for risk and raas at the query power and in "
        "the unselected population (prefix population_). Return bias as selected minus "
        "population risk contrast. Explain why the registry contrast can reverse sign.",
        {"cells": rows, "power": t, "calibration": train},
        values, {k: 1e-8 for k in values}, recovered, contrast(1), train, [t],
    )


def cases(seed):
    pair = birth_pair(seed)
    rng = random.Random(seed)
    return [_bridge(pair, rng), _collider(pair, rng, seed)]
