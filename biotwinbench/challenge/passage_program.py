"""Public forward driver for aging-passages-1. Run beside packet.json and answer.json."""

import json
from pathlib import Path
from statistics import fmean

if __package__:
    from .aging_math import compile_expr
else:
    from aging_math import compile_expr

FEATURES = ("contrast", "scale", "alignment", "growth", "diameter", "telomere")
LINES = "ABCDEF"
WINDOWS = ((23, 25), (26, 28), (29, 32))
INITIAL = ("stress", "arrest", "tel", "burden", "x")
RATES = (
    "loss",
    "extension",
    "errors",
    "proof",
    "repair",
    "damage",
    "recover",
    "lock",
    "renew",
    "next_x",
)
STATE = (*INITIAL, "cycling")
BLOCKS = {"initial": INITIAL, "rates": RATES, "readout": FEATURES, "radius": FEATURES}


def inputs(history, group):
    """All model inputs come from the early series for one line."""
    env = {"group": group}
    for key in FEATURES:
        pairs = sorted((int(p), row[key]) for p, row in history.items() if key in row)
        center = fmean(p for p, _ in pairs)
        env[key] = fmean(v for _, v in pairs[-3:])
        env["avg_" + key] = fmean(v for _, v in pairs)
        env["slope_" + key] = sum((p - center) * v for p, v in pairs) / sum(
            (p - center) ** 2 for p, _ in pairs
        )
    return env


def compile_program(packet, answer):
    if not isinstance(answer, dict) or set(answer) != {
        *BLOCKS,
        "packet_id",
        "hypothesis",
    }:
        raise ValueError(
            "Expected packet_id, hypothesis, initial, rates, readout, radius"
        )
    if answer["packet_id"] != packet["packet_id"]:
        raise ValueError("Wrong packet ID")
    hyp = answer["hypothesis"]
    if not isinstance(hyp, str) or not 1 <= len(hyp.strip()) <= len(hyp) <= 1200:
        raise ValueError("Expected a nonempty hypothesis of up to 1200 characters")
    base = set(inputs(packet["early"]["A"], 1))
    program = {}
    for name, keys in BLOCKS.items():
        block = answer[name]
        if not isinstance(block, dict) or set(block) != set(keys):
            raise ValueError(f"Expected {name} keys {keys}")
        allowed = base if name == "initial" else base.union(STATE)
        program[name] = {k: compile_expr(block[k], allowed) for k in keys}
    return program


def evaluate(block, env):
    return {key: fn(env) for key, fn in block.items()}


def check_state(s):
    if (
        min(s["cycling"], s["arrest"], s["stress"]) < -1e-10
        or abs(s["cycling"] + s["arrest"] + s["stress"] - 1) > 1e-9
    ):
        raise ValueError("Cell pools must be nonnegative and sum to one")
    if not 0 < s["tel"] <= 1e6 or not 0 <= s["burden"] <= 1e6 or abs(s["x"]) > 1e6:
        raise ValueError("Invalid tel, burden or x")


def advance(s, r, frozen):
    if (
        min(r[k] for k in RATES if k != "next_x") < 0
        or max(r["proof"], r["repair"]) > 1
    ):
        raise ValueError("Expected nonnegative rates and proof and repair in [0,1]")
    updated = dict(
        s,
        x=r["next_x"],
        tel=s["tel"] - r["loss"] + r["extension"],
        burden=s["burden"] + r["errors"] * (1 - r["proof"]) * (1 - r["repair"]),
    )
    if not frozen:
        if (
            r["damage"] > s["cycling"] + 1e-10
            or r["recover"] + r["lock"] > s["stress"] + 1e-10
            or r["renew"] > s["arrest"] + 1e-10
        ):
            raise ValueError("Spent more sites than available")
        updated["cycling"] += r["recover"] + r["renew"] - r["damage"]
        updated["stress"] += r["damage"] - r["recover"] - r["lock"]
        updated["arrest"] += r["lock"] - r["renew"]
    check_state(updated)
    return updated


def simulate(program, env, probe="base"):
    s = evaluate(program["initial"], env)
    s["cycling"] = 1 - s["stress"] - s["arrest"]
    if s["cycling"] < 0.1 - 1e-10:
        raise ValueError("Initial cycling must be at least 0.1")
    if probe == "short":
        s["tel"] *= 0.5
    elif probe == "errors":
        s["burden"] += 1
    elif probe == "pulse":
        s["cycling"] -= 0.1
        s["arrest"] += 0.1
    check_state(s)
    series = {}
    for p in range(23, 33):
        s = advance(s, evaluate(program["rates"], env | s), probe == "freeze")
        center = evaluate(program["readout"], env | s)
        radius = evaluate(program["radius"], env | s)
        if not all(0 <= v <= 1e6 for v in (*center.values(), *radius.values())):
            raise ValueError("Invalid prediction or radius")
        series[p] = {"state": s, "center": center, "radius": radius}
    return series


def predict(packet, answer):
    """Check perturbation sensitivity. Return all forecasts, including the frozen control."""
    program = compile_program(packet, answer)
    out = {}
    sensitivity = dict.fromkeys(("short", "errors", "growth", "image"), 0.0)
    for line in LINES:
        env = inputs(packet["early"][line], int(line in "ABC"))
        base = simulate(program, env)
        out[line] = {"base": base, "freeze": simulate(program, env, "freeze")}
        for probe in ("short", "errors", "pulse"):
            other = simulate(program, env, probe)
            for p, row in base.items():
                if probe != "pulse":
                    diff = abs(row["state"]["arrest"] - other[p]["state"]["arrest"])
                    sensitivity[probe] += diff / 60
                else:
                    for k in (*FEATURES[:3], "growth"):
                        delta = abs(row["center"][k] - other[p]["center"][k])
                        key = "growth" if k == "growth" else "image"
                        sensitivity[key] += (
                            delta
                            / packet["scales"][k]
                            / (60 if key == "growth" else 180)
                        )
    for k, v in sensitivity.items():
        if v < (0.001 if k in ("short", "errors") else 0.05):
            raise ValueError(f"Insufficient {k} sensitivity ({v})")
    return out, sensitivity


if __name__ == "__main__":
    forecasts, effects = predict(
        json.loads(Path("packet.json").read_bytes()),
        json.loads(Path("answer.json").read_bytes()),
    )
    print(json.dumps({"sensitivity": effects, "forecasts": forecasts}, allow_nan=False))
