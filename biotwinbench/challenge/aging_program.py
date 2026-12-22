"""Public forward driver for aging-simulation-1. No observations or fitted rates."""

import json
import math
from statistics import fmean

if __package__:
    from .aging_math import compile_expr
else:
    from aging_math import compile_expr

TISSUES = [
    "blood",
    "muscle",
    "skin",
    "fat",
    "colon",
    "gut",
    "liver",
    "aorta",
    "spleen",
    "lung",
    "ovary",
]
RNA = ["aorta", "spleen", "liver", "lung", "muscle", "colon", "skin", "ovary"]
START = ["tel", "mut", "healthy", "stressed", "arrested", "vacant", "x", "y"]
FLOWS = [
    "loss",
    "extension",
    "errors",
    "proof",
    "repair",
    "background",
    "stress",
    "recover",
    "arrest",
    "clear",
    "replace",
    "next_x",
    "next_y",
]
READ = ["rna", "grip", "pwv"]
LIMIT = 1e-9


def _keys(obj, fields):
    if type(obj) is not dict or set(obj) != set(fields):
        raise ValueError("Expected exactly " + ", ".join(fields))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def decode(raw):
    _require(len(raw) <= 32000, "Submission exceeds 32000 bytes")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Malformed or duplicate-key JSON") from exc


def _compile(obj, fields, names):
    _keys(obj, fields)
    return {k: compile_expr(obj[k], names) for k in fields}


def _values(formulas, env):
    return {key: fn(env) for key, fn in formulas.items()}


def _check(s):
    pools = [s[k] for k in START[2:6]]
    _require(
        min(pools) >= -LIMIT and abs(sum(pools) - 1) <= LIMIT,
        "Cell pools must sum to one and stay nonnegative",
    )
    _require(
        0 < s["tel"] <= 30 and 0 <= s["mut"] <= 1e7,
        "Invalid telomere or mutation stock",
    )


def _context(tissue, female):
    return {**{k: int(k == tissue) for k in TISSUES}, "female": female}


class Program:
    def __init__(self, submission, packet):
        _keys(
            submission,
            [
                "packet_id",
                "initial",
                "annual",
                "readout",
                "daily",
                "radius",
                "hypothesis",
            ],
        )
        _require(submission["packet_id"] == packet["packet_id"], "Wrong packet")
        note = submission["hypothesis"]
        _require(
            type(note) is str and 40 <= len(note.strip()) <= 1500,
            "Expected a hypothesis and limitations",
        )
        try:
            note.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("Invalid text encoding") from exc
        self.radius = submission["radius"]
        _keys(self.radius, [b["id"] for b in packet["batteries"]])
        for b in packet["batteries"]:
            r = self.radius[b["id"]]
            _require(
                type(r) in (int, float) and 0 < r <= 2 * b["tolerance"],
                "Invalid radius",
            )
        static = TISSUES + ["female"]
        names = static + START + ["load"]
        self.initial = _compile(submission["initial"], START, static)
        self.annual = _compile(submission["annual"], FLOWS, names + ["age"])
        self.readout = _compile(submission["readout"], READ, names)
        self.daily = _compile(
            submission["daily"],
            ["next_gap", "next_z"],
            names + ["age", "deficit", "gap", "z"],
        )

    def advance(self, env):
        f = _values(self.annual, env)
        _require(min(f[k] for k in FLOWS[:-2]) >= 0, "Negative molecular or cell flow")
        _require(f["proof"] <= 1 and f["repair"] <= 1, "Fraction exceeds one")
        _require(
            f["stress"] <= env["healthy"] + LIMIT
            and f["recover"] + f["arrest"] <= env["stressed"] + LIMIT
            and f["clear"] <= env["arrested"] + LIMIT
            and f["replace"] <= env["vacant"] + LIMIT,
            "Overspent cell pool",
        )
        state = {
            "tel": env["tel"] - f["loss"] + f["extension"],
            "mut": env["mut"]
            + f["errors"] * (1 - f["proof"]) * (1 - f["repair"])
            + f["background"],
            "healthy": env["healthy"] - f["stress"] + f["recover"] + f["replace"],
            "stressed": env["stressed"] + f["stress"] - f["recover"] - f["arrest"],
            "arrested": env["arrested"] + f["arrest"] - f["clear"],
            "vacant": env["vacant"] + f["clear"] - f["replace"],
            "x": f["next_x"],
            "y": f["next_y"],
        }
        _check(state)
        return state, f

    def simulate(self, female, perturb=None):
        contexts = {t: _context(t, female) for t in TISSUES}
        states = {t: _values(self.initial, ctx) for t, ctx in contexts.items()}
        history = {}
        for age in range(20, 91):
            if age == 45 and perturb:
                s = states["liver"]
                if perturb == "pulse":
                    transfer = 0.1 * s["healthy"]
                    s["healthy"] -= transfer
                    s["arrested"] += transfer
                elif perturb == "short":
                    s["tel"] *= 0.85
                elif perturb == "burden":
                    s["mut"] += 500
            load = fmean(s["arrested"] for s in states.values())
            history[age] = {}
            for t, s in states.items():
                _check(s)
                env = dict(contexts[t], **s, load=load, age=age)
                outputs = _values(self.readout, env)
                _require(
                    outputs["grip"] > 0 and outputs["pwv"] > 0, "Nonpositive readout"
                )
                row = history[age][t] = dict(env, **outputs)
                if age < 90:
                    states[t], flows = self.advance(env)
                    row.update(flows)
        return history

    def acute(self, start, deficit, days):
        gap, z = deficit, 0
        result = []
        for day in range(1, max(days) + 1):
            f = _values(self.daily, dict(start, deficit=deficit, gap=gap, z=z))
            gap, z = f["next_gap"], f["next_z"]
            _require(0 <= gap <= 1, "Relative volume deficit outside [0,1]")
            if day in days:
                result.append(100 * (1 - gap / deficit))
        return result


def _varies(a, b, tissue, fields):
    return any(
        abs(a[i][tissue][k] - b[i][tissue][k]) > 1e-8
        for i in range(46, 66)
        for k in fields
    )


def validate_program(program):
    base = program.simulate(0)
    other = program.simulate(1)
    for fld in (
        "loss",
        "extension",
        "errors",
        "proof",
        "repair",
        "stress",
        "recover",
        "arrest",
        "clear",
        "replace",
    ):
        _require(
            any(base[i][t][fld] > 0 for i in range(20, 90) for t in TISSUES),
            "Missing flux " + fld,
        )
    _require(
        any(
            0 < r["proof"] < 1 and 0 < r["repair"] < 1 and r["errors"] > 0
            for i in range(20, 90)
            for r in base[i].values()
        ),
        "Inactive error correction",
    )
    for mode in ("short", "burden"):
        _require(
            _varies(base, program.simulate(0, mode), "liver", START[2:6]),
            "Missing cell response to " + mode,
        )
    pulse = program.simulate(0, "pulse")
    _require(_varies(base, pulse, "liver", ["rna"]), "Missing local RNA response")
    _require(
        _varies(base, pulse, "muscle", ["grip"])
        and _varies(base, pulse, "aorta", ["pwv"]),
        "Missing remote organ response",
    )
    for t in ("muscle", "liver"):
        for a in (25, 75):
            for d in (0.05, 0.65):
                program.acute(base[a][t], d, [365])
        first = program.acute(base[45][t], 0.2, [14, 90])
        second = program.acute(pulse[45][t], 0.2, [14, 90])
        _require(
            any(abs(x - y) > 1e-8 for x, y in zip(first, second)),
            "Missing pulse effect on " + t + " recovery",
        )
    return base, other


def predictions(submission, packet):
    program = Program(submission, packet)
    male, female = validate_program(program)

    def series(t, k, age, sex=0):
        return (male if sex == 0 else female)[age][t][k]

    def avg(t, k, age):
        return fmean(series(t, k, age, sex) for sex in (0, 1))

    tls, muts, rna, grip, pwv, recovery = [], [], [], [], [], []
    for t in ("blood", "muscle", "skin", "fat"):
        tls.extend([avg(t, "tel", 44), avg(t, "tel", 20) - avg(t, "tel", 60)])
    for t in ("blood", "colon", "gut", "liver"):
        muts.append((avg(t, "mut", 70) - avg(t, "mut", 20)) / 50)
    for t in RNA:

        def band(start, end, t=t):
            return fmean(
                (series(t, "rna", a, 1) if t == "ovary" else avg(t, "rna", a))
                for a in range(start, end)
            )

        anchor = band(20, 40)
        rna.extend(band(a, a + 10) - anchor for a in (40, 50, 60))
    for sex in (0, 1):
        anchor = series("muscle", "grip", 30, sex)
        grip.extend(
            100 * series("muscle", "grip", a, sex) / anchor
            for a in range(20, 81, 10)
            if a != 30
        )
    pwv.extend(
        100 * avg("aorta", "pwv", a) / avg("aorta", "pwv", 30)
        for a in range(20, 81, 5)
        if a != 30
    )
    for case in packet["visits"]:
        values = [
            program.acute(
                (male, female)[sex][case["age"]][case["tissue"]],
                case["deficit"],
                case["days"],
            )
            for sex in case["sexes"]
        ]
        recovery.extend(map(fmean, zip(*values, strict=True)))
    out = {
        "telomere": tls,
        "mutations": muts,
        "rna": rna,
        "grip": grip,
        "artery": pwv,
        "recovery": recovery,
    }
    for b in packet["batteries"]:
        values = out[b["id"]]
        _require(
            len(values) == b["n"]
            and all(math.isfinite(x) and abs(x) <= 1e12 for x in values),
            "Invalid prediction",
        )
    return out


if __name__ == "__main__":
    from pathlib import Path

    packet = json.loads(Path("packet.json").read_bytes())
    print(
        json.dumps(
            predictions(decode(Path("answer.json").read_bytes()), packet), indent=2
        )
    )
