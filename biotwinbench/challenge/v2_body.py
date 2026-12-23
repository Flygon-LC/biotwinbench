"""Public ten-system synthetic forecast driver. All organ updates are synchronous."""

import math

if __package__:
    from .aging_math import compile_expr
else:
    from aging_math import compile_expr


BODY_DEFAULT = {
    "damage": "0.009 + 0.00027*(age-30) + 0.06*remote_p + 0.04*remote_v",
    "heal": "0.48*repair",
    "arrest": "0.012 + 0.00025*(age-30)",
    "loss": 0.05,
    "clear": "0.12*clearance",
    "refill": 0.21,
}
BODY_RULES = [
    (
        "One shared set of six annual fractions for all ten synthetic tissues. "
        "Each visit lists [f,p,v] = functional, persistent and vacant site fractions. "
        "The remaining pool o = 1-f-p-v combines all other sites."
    ),
    (
        "Inputs f,p,v,o are current fractions. A suffix 0 or 1 gives a fixed initial "
        "or year-one value (f0,p0,v0,o0,f1,p1,v1,o1). age is age in years at the "
        "start of this step. hit is 1 in the initially injured tissue and 0 elsewhere. "
        "repair and clearance are the disclosed global rate multipliers."
    ),
    (
        "remote_p and remote_v are current means over the other nine tissues. "
        "Isolation substitutes local p and v. Both runs must be valid."
    ),
    (
        "Use numbers or arithmetic formulas for damage f->o, heal o->f, arrest o->p, "
        "loss o->v, clear p->v, refill v->f. Each is a fraction of its source in [0,1]. "
        "heal + arrest + loss must be at most 1. All transfers use the old pools."
    ),
    (
        "The driver starts at year 1, advances all tissues together once per year, "
        "and returns years 2, 4 and 6 in that order. No later observation feeds back. "
        "BODY_DEFAULT in v2_body.py is a simple age and remote-load reference."
    ),
]

_POOLS = ("f", "p", "v", "o")
_NAMES = {
    "age",
    "hit",
    "repair",
    "clearance",
    "remote_p",
    "remote_v",
    *(k + suffix for suffix in ("", "0", "1") for k in _POOLS),
}


def _fraction(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Expected body fractions in [0, 1]")
    return value


def _observed(visit):
    if len(visit) != 10:
        raise ValueError("Expected ten organs per body visit")
    out = []
    for row in visit:
        f, p, v = map(_fraction, row)
        out.append((f, p, v, _fraction(1 - math.fsum((f, p, v)))))
    return out


def _advance(pools, env, equations):
    f, p, v, o = pools
    damage, heal, arrest, loss, clear, refill = (_fraction(fn(env)) for fn in equations)
    leaving = math.fsum((heal, arrest, loss))
    if leaving > 1:
        raise ValueError("Body heal + arrest + loss exceeds the other pool")
    new = (
        f * (1 - damage) + o * heal + v * refill,
        p * (1 - clear) + o * arrest,
        v * (1 - refill) + o * loss + p * clear,
        o * (1 - leaving) + f * damage,
    )
    if abs(math.fsum(new) - 1) > 1e-12:
        raise ValueError("Body site conservation failed")
    return new


def forecast(case, program, *, isolated=False):
    """Return three snapshots without reading beyond the two input visits."""
    if not isinstance(program, dict) or program.keys() != BODY_DEFAULT.keys():
        raise ValueError("Expected six body transfer equations")
    equations = [compile_expr(program[k], _NAMES) for k in BODY_DEFAULT]
    initial = _observed(case["visits"][0])
    current = _observed(case["visits"][1])
    injured = case["injured"]
    if type(injured) is not int or not 0 <= injured < 10:
        raise ValueError("Expected an injured tissue index in 0..9")
    fixed = []
    for i, (before, after) in enumerate(zip(initial, current, strict=True)):
        fixed.append(
            {
                "hit": int(i == injured),
                "repair": case["repair"],
                "clearance": case["clearance"],
                **{k + "0": x for k, x in zip(_POOLS, before, strict=True)},
                **{k + "1": x for k, x in zip(_POOLS, after, strict=True)},
            }
        )

    output = []
    for year in range(1, 6):
        following = []
        for i, pools in enumerate(current):
            env = fixed[i] | dict(zip(_POOLS, pools, strict=True))
            env["age"] = case["age"] + year
            for index, key in ((1, "remote_p"), (2, "remote_v")):
                env[key] = (
                    pools[index]
                    if isolated
                    else math.fsum(
                        row[index] for j, row in enumerate(current) if j != i
                    )
                    / 9
                )
            following.append(_advance(pools, env, equations))
        current = following
        if year in (1, 3, 5):
            output.append([list(row[:3]) for row in current])
    return output
