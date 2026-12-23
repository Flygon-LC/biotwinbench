"""BioTwinBench 2.0 pilot. Shared executable forecast engine and public objective."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

if __package__:
    from .aging_math import compile_expr
    from .v2_body import BODY_DEFAULT, BODY_RULES, forecast
    from .v2_moments import clinical, control
else:
    from aging_math import compile_expr
    from v2_body import BODY_DEFAULT, BODY_RULES, forecast
    from v2_moments import clinical, control

WEIGHTS = {
    "telomere": 10,
    "polymerase": 10,
    "senescence": 10,
    "mitochondria": 10,
    "epigenetic": 5,
    "immune": 10,
    "regeneration": 10,
    "longitudinal": 15,
    "coupling": 10,
    "body": 10,
}
CELL = ["tel", "growth", "sen", "basal", "peak", "clock", "il6"]
BLOOD = ["slope", "width", "tert", "terc"]
CRYPT = ["sbs", "indel", "content"]
MODES = {
    "reference": "Reference",
    "trend": "Linear trend",
    "ridge": "Ridge",
    "local": "Local ridge",
}
SCALE = {
    "blood": [12, 0.3, 0.4, 0.4],
    "crypt": [0.35, 0.35, 0.25],
    "cell": [1.0] * 7,
    "muscle": [0.06, 0.10],
    "body": [0.022, 0.005, 0.016],
}
CONTRACT = [
    "Submit answer.json, starting from starter.json. Keep exactly the keys and shapes. Use one program across all held-out cases. Write hypothesis (1..1500 ASCII chars), including recognition of public measurements and limitations. No encoded answers, IDs, lookup tables or per-case branches. Packet includes development data only. The reference in starter.json uses local p,v instead of remote means. Maximum answer size 49152 bytes. Preserve packet_id.",
    "Equation entries can be constants or ASCII arithmetic expressions up to 400 chars and 128 AST nodes (includes context nodes and operators), + - * / ** (literal integer powers -4..4), min/max (2..6 arguments), abs, sqrt, exp, log. Updates are simultaneous, using old values. See the driver. No Python submission. A numerical failure on a hidden case invalidates the entry. Keep formulas robust.",
    "Cohorts: for each panel, one affine second-order recurrent system. Input snapshots z0, z1. Recursively forecast two more snapshots z_next=z+bias+a*z+b*(z-zprev) with matrix products. Supply numeric square matrices a,b and vector bias, every coefficient within [-3,3]. z uses train input means and SDs. Each panel provides E[uu^T] for u=[1,z0,z1,z2,z3], in names order. No participant rows. Test people are disjoint. COMET lung function and blood RNA ~4 month intervals, PBC liver study ~annual, iPOP blood measurements ~six months. Visits are approximate.",
    "Longitudinal scores COMET fvc_pp and dlco_pp, PBC all channels, iPOP all except WBC, equal cohorts. Immune scores iPOP WBC, COMET il6 and gdf15 RNA, and log cell IL6, equal sources. These are proxies only. Coupling repeats iPOP separately for each of six targets with BOTH initial inputs of that target set to train mean (z=0). Same equations. Uncoupled diagnostic zeros all off-diagonal a,b coefficients and disables body remote links. A second benchmark fits local ridge from scratch.",
    "Cell fields in order tel, growth, sen, basal, peak, clock, il6 denote T/S, doublings/day, DNAmSen, basal and max respiration, Horvath2, log(1+normalized IL6). Each is z-scaled from three early windows of four passages. Use last two early snapshots to predict two further windows. Each cell formula gives the NEXT LEVEL in z units using any of the seven names, their last increments d_tel through d_il6 and group (1 mitochondrial disease background, 0 reference). No access to future data. Development self-check predicts third from first two. Senescence averages sen and growth, mitochondrial averages basal and peak, epigenetic uses clock. No direct senescent-cell counts.",
    "Blood: using length at age 18 in kb (length) and signed childhood slope bp/year (child), estimate signed adult slope bp/year (slope), 10–90 percentile width in kb (width) and age-adjusted length differences in kb for TERT and TERC carriers (tert,terc). Development has two bulk populations. Four cell subsets withheld. Cross-sectional.",
    "Crypt: predict older-group mean substitution count, indel count and relative telomere content from younger aggregates for two inherited proofreading backgrounds. For each of 20 equal steps add dt times each equation to the stocks sbs, indel, content. dt=(older age-younger age)/20 years. Inputs sbs, indel, content, age (current), sbs0, indel0, content0, age0. Positive stocks required. Older mean ages between 60 and 75. Scored in natural logs. Polymerase averages both mutation classes. Telomere averages blood, cell tel and crypt content equally. These are different people at the two ages. Development checks stability to age 70, no crypt test labels.",
    "Muscle: s and f are size and strength ratios to pre-disuse means. Start at s0,f0 (first values of size,force). Add ds and df daily from s,f,s0,f0,age,usual,aerobic (last two flags are both zero for resistance). Require both ratios in [0.1,3] through day 120. Score both endpoints at reported days, visits within arms within studies equally. Five withheld published studies.",
    *BODY_RULES,
    "Each sigma field is a vector of positive forecast SDs in the described order, common over steps, within [0.01,10] times its starter value. Clinical sigma keys match cohorts. masked is separate for the coupling test. Body sigmas [functional,persistent,vacant] use fractions. Blood [slope,width,tert,terc], crypt [log SBS,log indels,log content], cell in z, muscle in ratios. All scores use mean log(SD)+MSE/(2 SD^2), smaller is better. Each component earns 100/(1+exp(loss-reference loss)) before weighting. Matching the fixed reference earns 50. Coupling and body also pay each positive excess loss vs own uncoupled version. Weights are in packet. For body, injured vs remaining organs count equally at years 2,4,6. Held-out cases are older (60–83), with paired changes of repair and clearance. Synthetic only.",
    "Run python3 -B v2_engine.py to validate and get the development diagnostics. These include only training data, no accuracy for the older crypts. For the published comparison only, the operator reruns all entrants on hidden observations. Test labels and full cases do not go to entrants.",
]


def strict(raw):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate JSON key")
        return obj

    def finite(s):
        v = float(s)
        if not math.isfinite(v):
            raise ValueError("Non-finite JSON")
        return v

    return json.loads(
        raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite
    )


def start(train, packet_id):
    cohorts = {}
    sigma = {k: v.copy() for k, v in SCALE.items()}
    for key, panel in train["cohorts"].items():
        d = len(panel["names"])
        cohorts[key] = {
            "bias": [0.0] * d,
            "a": [[0.0] * d for _ in range(d)],
            "b": [[0.0] * d for _ in range(d)],
        }
        for masked in [False, True] if key == "ipop" else [False]:
            errs = control(panel, panel, "persistence", masked=masked)
            sigma["masked" if masked else key] = [
                round(max(0.1, math.sqrt(fmean(c))), 8) for c in zip(*errs, strict=True)
            ]
    return {
        "packet_id": packet_id,
        "hypothesis": "Persistence and fixed rates. Replace with your hypothesis.",
        "cohorts": cohorts,
        "sigma": sigma,
        "cell": dict(zip(CELL, CELL)),
        "blood": dict(zip(BLOOD, [-35.5, 2.56, -2.75, -2.85])),
        "crypt": {
            "sbs": "sbs0/age0",
            "indel": "indel0/age0",
            "content": "-0.01*content",
        },
        "muscle": {"ds": "0.05*(1-s)", "df": "0.05*(1-f)"},
        "body": BODY_DEFAULT | {"damage": "0.009 + 0.00027*(age-30) + 0.06*p + 0.04*v"},
    }


def check(obj, base):
    def shape(x, y):
        if type(y) is dict:
            if type(x) is not dict or set(x) != set(y):
                raise ValueError("Expected keys " + str(list(y)))
            for k in y:
                shape(x[k], y[k])
        elif type(y) is list:
            if type(x) is not list or len(x) != len(y):
                raise ValueError("Expected vector of length " + str(len(y)))
            for u, v in zip(x, y, strict=True):
                shape(u, v)

    shape(obj, base)
    if obj["packet_id"] != base["packet_id"]:
        raise ValueError("Wrong packet")
    note = obj["hypothesis"]
    if (
        type(note) is not str
        or not note.isascii()
        or not note.strip()
        or len(note) > 1500
    ):
        raise ValueError("Write a hypothesis")
    for k, values in obj["sigma"].items():
        for v, ref in zip(values, base["sigma"][k], strict=True):
            if type(v) not in (int, float) or not 0.01 * ref <= v <= 10 * ref:
                raise ValueError("Bad SD in " + k)
    for m in obj["cohorts"].values():
        for row in [m["bias"], *m["a"], *m["b"]]:
            if any(type(v) not in (int, float) or not -3 <= v <= 3 for v in row):
                raise ValueError("Bad clinical coefficient")


def equations(program, names):
    return {k: compile_expr(v, names) for k, v in program.items()}


def step(eqs, state):
    return {k: fn(state) for k, fn in eqs.items()}


def cell_path(program, series, steps):
    old, x = series["visits"][-2:]
    delta = ["d_" + k for k in CELL]
    eq = equations(program, CELL + delta + ["group"])
    for _ in range(steps):
        env = (
            dict(zip(CELL, x))
            | dict(zip(delta, [v - u for u, v in zip(old, x, strict=True)]))
            | {"group": series["group"]}
        )
        old, x = x, [eq[k](env) for k in CELL]
        yield x


def crypt_path(program, source, age):
    x = {k: source[k] for k in CRYPT}
    env = {k + "0": source[k] for k in [*CRYPT, "age"]}
    eq = equations(program, [*env, *CRYPT, "age"])
    dt = (age - source["age"]) / 20
    for i in range(20):
        rates = step(eq, env | x | {"age": source["age"] + i * dt})
        x = {k: x[k] + dt * rates[k] for k in CRYPT}
        if not all(0 < v <= 1e9 for v in x.values()):
            raise ValueError("Invalid crypt stocks")
    return x


def muscle_path(program, source):
    s, f = source["size"][0], source["force"][0]
    env = {
        "age": source["age"],
        "s0": s,
        "f0": f,
        "usual": int(source["mode"] == "usual"),
        "aerobic": int(source["mode"] == "aerobic"),
    }
    eq = equations(program, [*env, "s", "f"])
    for day in range(1, 121):
        rates = step(eq, env | {"s": s, "f": f})
        s, f = s + rates["ds"], f + rates["df"]
        if not (0.1 <= s <= 3 and 0.1 <= f <= 3):
            raise ValueError("Invalid muscle stocks")
        if day in source["days"]:
            yield [s, f]


def validate_cases(program, train):
    """Exercise the second cell step on the same early inputs used at test."""
    for series in train["cells"]["series"]:
        list(cell_path(program["cell"], series, 2))


def validation(train):
    return {
        "cohorts": train["cohorts"],
        "blood": train["blood"],
        "body": train["body"],
        "cells": [[r["visits"][-1]] for r in train["cells"]["series"]],
        "muscle": train["muscle"],
        "crypt": [],
    }


def scores(packet, obs, program, *, isolated=False, method=None):
    """Return loss trees. The first two keys select a component and equal-weight subgroups."""
    train = packet["train"]
    check(program, start(train, packet["packet_id"]))
    rows = []

    def add(domain, group, name, mse, sigma):
        if not 0 <= mse <= 1e30:
            raise ValueError("Invalid forecast error")
        rows.append(
            (
                domain,
                str(group),
                str(name),
                mse,
                sigma,
                math.log(sigma) + 0.5 * mse / sigma**2,
            )
        )

    sd = program["sigma"]
    for key, panel in obs["cohorts"].items():
        for mask in [False, True] if key == "ipop" else [False]:
            if method:
                err = control(train["cohorts"][key], panel, method, masked=mask)
            else:
                err = clinical(
                    panel, program["cohorts"][key], masked=mask, diagonal=isolated
                )
            for h, errors in enumerate(err):
                for j, e in enumerate(errors):
                    immune = (key == "ipop" and j == 5) or (key == "comet" and j >= 2)
                    domain = (
                        "coupling" if mask else "immune" if immune else "longitudinal"
                    )
                    add(domain, key, j, e, sd["masked" if mask else key][j])
    eq = equations(program["blood"], ["length", "child"])
    for row in obs["blood"]:
        y = step(eq, {k: row[k] for k in ("length", "child")})
        for j, k in enumerate(BLOOD):
            add("telomere", "blood", k, (row[k] - y[k]) ** 2, sd["blood"][j])
    for i, row in enumerate(train["crypt"]):
        target = obs["crypt"][i] if obs["crypt"] else None
        y = crypt_path(program["crypt"], row, target["age"] if target else 70)
        if target:
            for j, k in enumerate(CRYPT):
                add(
                    "telomere" if j == 2 else "polymerase",
                    "crypt",
                    k,
                    math.log(y[k] / target[k]) ** 2,
                    sd["crypt"][j],
                )
    parts = [
        "telomere",
        "senescence",
        "senescence",
        "mitochondria",
        "mitochondria",
        "epigenetic",
        "immune",
    ]
    for line, (series, targets) in enumerate(
        zip(train["cells"]["series"], obs["cells"], strict=True)
    ):
        origin = (
            series if len(targets) == 2 else series | {"visits": series["visits"][:2]}
        )
        for pred, actual in zip(
            cell_path(program["cell"], origin, len(targets)), targets, strict=True
        ):
            for j, t in enumerate(actual):
                if t is not None:
                    add(parts[j], "cell", line, (pred[j] - t) ** 2, sd["cell"][j])
    for arm, row in enumerate(obs["muscle"]):
        for h, pred in enumerate(muscle_path(program["muscle"], row), 1):
            for j, k in enumerate(("size", "force")):
                add(
                    "regeneration",
                    row["study"],
                    arm,
                    (pred[j] - row[k][h]) ** 2,
                    sd["muscle"][j],
                )
    for case_id, case in enumerate(obs["body"]):
        initial = case | {"visits": case["visits"][:2]}
        paths = forecast(initial, program["body"], isolated=isolated)
        for path, actual in zip(paths, case["visits"][2:], strict=True):
            for i, (pred, truth) in enumerate(zip(path, actual, strict=True)):
                for j, (v, t) in enumerate(zip(pred, truth, strict=True)):
                    add(
                        "body",
                        "local" if i == case["injured"] else "remote",
                        case_id,
                        (v - t) ** 2,
                        sd["body"][j],
                    )
    return rows


def losses(rows):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for component, group, key, _, _, loss in rows:
        groups[component][group][key].append(loss)
    return {
        name: fmean(
            fmean(fmean(values) for values in block.values())
            for block in source.values()
        )
        for name, source in groups.items()
    }


def points(loss, ref, off=None):
    def value(k):
        diff = loss[k] - ref[k]
        if off and k in ("coupling", "body"):
            diff += max(0, loss[k] - off[k])
        return round(100 / (1 + math.exp(min(diff, 700))), 6)

    parts = {k: value(k) for k in loss}
    total = round(
        math.fsum(v * WEIGHTS[k] for k, v in parts.items())
        / sum(WEIGHTS[k] for k in parts),
        6,
    )
    return total, parts


if __name__ == "__main__":
    packet = strict(Path("packet.json").read_bytes())
    obs = validation(packet["train"])
    raw = Path("answer.json").read_bytes()
    if len(raw) > 49152:
        raise ValueError("49152 byte maximum")
    program = strict(raw)
    validate_cases(program, packet["train"])
    ref = losses(scores(packet, obs, start(packet["train"], packet["packet_id"])))
    loss = losses(scores(packet, obs, program))
    off = losses(scores(packet, obs, program, isolated=True))
    print("Development only. Crypt unscored. Test-time checks include hidden cases.")
    print(points(loss, ref, off))
