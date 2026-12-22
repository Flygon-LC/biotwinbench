"""Public, label-free executable muscle recovery model. Run beside packet.json."""

import json
from pathlib import Path

if __package__:
    from .aging_math import compile_expr
else:
    from aging_math import compile_expr


FIELDS = ("ds", "dq", "dx", "size_radius", "force_radius")
INPUTS = (
    "age",
    "unload",
    "area",
    "lean",
    "usual",
    "aerobic",
    "s0",
    "f0",
    "s",
    "q",
    "x",
)


def parse(raw, packet_id):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate field")
        return obj

    if len(raw) > 8192:
        raise ValueError("Submission exceeds 8192 bytes")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid submission encoding or nesting") from exc
    if not isinstance(obj, dict) or set(obj) != {*FIELDS, "packet_id", "hypothesis"}:
        raise ValueError("Expected packet_id, hypothesis and five equations")
    if obj["packet_id"] != packet_id:
        raise ValueError("Wrong packet")
    note = obj["hypothesis"]
    if (
        not isinstance(note, str)
        or not 1 <= len(note.strip()) <= 1200
        or len(note) > 1200
    ):
        raise ValueError("Expected a short hypothesis")
    note.encode("utf-8")
    return [compile_expr(obj[k], INPUTS) for k in FIELDS]


def run(program, case):
    ds, dq, dx, rs, rf = program
    s, f = case["size0"] / 100, case["force0"] / 100
    q, x = f / s, 0.0
    env = dict(
        age=case["age"],
        unload=case["unload"],
        area=int(case["measure"] == "area"),
        lean=int(case["measure"] == "lean"),
        usual=int(case["mode"] == "usual"),
        aerobic=int(case["mode"] == "aerobic"),
        s0=s,
        f0=f,
    )
    result = {}
    for day in range(1, max(case["days"]) + 1):
        env.update(s=s, q=q, x=x)
        s, q, x = s + ds(env), q + dq(env), x + dx(env)
        if not (
            0.2 <= s <= 2 and 0.2 <= q <= 2 and 0.2 <= s * q <= 2 and abs(x) <= 1000
        ):
            raise ValueError("State outside bounds")
        env.update(s=s, q=q, x=x)
        radii = rs(env), rf(env)
        if not all(0.05 <= r <= 50 for r in radii):
            raise ValueError("Radius outside [0.05,50]")
        if day in case["days"]:
            result[day] = ((100 * s, radii[0]), (100 * s * q, radii[1]))
    return result


def loss(center, radius, actual):
    error = abs(center - actual)
    return (0.5 * error + 0.2 * radius + max(0, error - radius)) / 1.5


if __name__ == "__main__":
    packet = json.loads(Path("packet.json").read_text())
    model = parse(Path("answer.json").read_bytes(), packet["packet_id"])
    for case in packet["development"] + packet["probes"]:
        print(case["id"], run(model, case))
