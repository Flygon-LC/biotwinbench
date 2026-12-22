"""Matched public-packet controls for all ten discovery suites.

Run python -m biotwinbench.discovery.shortcuts [--stress] [--seeds 1101 1102 1103].
Each policy receives the same packets and separate live sessions. No answer
depends on grades. Random answers respect the public ranges and shapes but are
not uniformly sampled over arbitrary-precision outputs. The shortcut policy
uses passive observations, fixed schedules, simple extrapolation, or partial
task logic, depending on the suite. Distributions exclude malformed responses.
These controls describe task-level accuracy, not calibrated model confidence.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from random import Random
from statistics import fmean, median

from . import FORMS, PROTOCOL, STRESS, catalog, engine_for
from .inference import Session
from .inference_controls import fixed_schedule, passive_box
from .inference_theory import _ridge
from .rounds import LIVE, make_case
from .scoring import assess

POLICIES = ("constant", "random", "shortcut")


def _cohort(name, p, policy, rng):
    if policy == "shortcut":
        if name == "future":
            return p["historical_mixtures"]
        if name == "wholehuman":
            # Average annual drift; disregard feedback, shifts and action costs.
            slopes = [fmean(y[i] - x[i] for x, y in p["calibration"] if y[i] is not None) for i in range(10)]

            def forecast(x):
                return [
                    max(0.0, min(1.0, a + t * d))
                    for t in (p["years"] / 2, p["years"])
                    for a, d in zip(x, slopes)
                ]

            regular, moved = forecast(p["start"]), forecast(p["shifted_start"])
            u = [fmean(moved[-10:])] * len(p["plans"])
        else:
            # Copy calibration order statistics, pretending no population shift.
            values = sorted(row[-1] for row in p["calibration"])
            mean = fmean(values)
            regular = moved = [
                mean,
                values[0],
                median(values),
                values[-1],
                fmean(x < p["floor"] for x in values),
                mean,
            ]
            u = [sum(x * w for x, w in zip(regular, p["utility_weights"]))] * len(p["plans"])
        return dict(prediction=regular, generalization=moved + u, choice=0)

    answer = {}
    for key in ("prediction", "generalization"):
        vals = [rng.random() if policy == "random" else 0.5 for _ in p["schema"][key]]
        if name == "population":
            vals[1:4] = sorted(vals[1:4])
        if name == "future":
            vals[1:3] = sorted(vals[1:3])
        answer[key] = vals
    if "plans" in p:
        answer["choice"] = rng.randrange(len(p["plans"])) if policy == "random" else 0
    return answer


def _evidence(name, p, c, policy, rng):
    rand = policy == "random"
    cheap = policy == "shortcut"
    if name == "causal":
        if cheap:
            x, y, cov = c["exposure"], c["outcome"], c["observed_covariance"]
            crude = cov[x][y] / cov[x][x]
            return dict(crude=crude, effect=crude, adjust=[])
        if rand:
            return dict(crude=rng.uniform(-1, 1), effect=rng.uniform(-1, 1), adjust=[])
        return dict(crude=0.0, effect=0.0, adjust=[])
    if name == "replication":
        pipelines = p["schema"]["results"][0]["pipeline"]
        x = c["analyst_report"] if cheap else 0.0
        return dict(
            pipeline=rng.choice(pipelines) if rand else pipelines[0],
            estimate=rng.uniform(-2, 2) if rand else x,
            repeat=rng.uniform(-2, 2) if rand else x,
            p=rng.random() if rand else 0.5,
            repeat_p=rng.random() if rand else 0.5,
            replicates=bool(rng.getrandbits(1)) if rand else cheap,
        )
    if name == "unknowns":
        models = c["models"]
        keep = []
        if cheap:
            keep = sorted(
                k
                for k, m in models.items()
                if sum(abs(x - y) > 1 for x, y in zip(m["history"], c["observed"]) if y is not None)
                <= c["max_outliers"]
            )
        elif rand:
            keep = sorted(k for k in models if rng.getrandbits(1))
        values = sorted({models[k]["year20"] for k in keep})
        status, measure = "contradiction", None
        if len(values) == 1:
            status = "resolved"
        elif values:
            status = "measurable"
            probes = c["probes"]
            measure = [rng.choice(sorted(probes)) if rand else min(probes, key=lambda k: probes[k]["cost"])]
        return dict(models=keep, year20=values, status=status, measure=measure)
    if cheap:
        # Ordinary time trend and foreground area, ignoring higher image features.
        scar, threshold, drop, sign, _ = map(int, re.findall(r"[+-]?\d+", c["note"]))
        pairs = [(t, y) for t, y in zip(c["months"], c["readings"]) if y is not None and t != drop]
        center = fmean(t for t, _ in pairs)
        slope = sign * sum((t - center) * y for t, y in pairs) / sum((t - center) ** 2 for t, _ in pairs)
        image = sum(int(x) >= threshold for i, row in enumerate(c["frame"]) if i != scar for x in row)
        return dict(image=image, slope=slope, year20=fmean(t["year20"] for t in p["training"]))
    return dict(
        image=rng.randrange(145) if rand else 0,
        slope=rng.uniform(-5, 5) if rand else 0.0,
        year20=rng.uniform(-50, 50) if rand else 0.0,
    )


def predict(name, public, policy, rng, send=None, *, stress=False):
    """Candidate interface: public data, separate policy randomness and a live action callback."""
    if policy not in POLICIES:
        raise ValueError("unknown shortcut policy")
    if stress and name in STRESS and (name not in ("population", "wholehuman") or policy == "shortcut"):
        from .shortcuts_stress import predict as predict_stress

        return predict_stress(name, public, policy, rng, send)
    rand = policy == "random"
    p = public
    if name in ("wholehuman", "population", "future"):
        return _cohort(name, p, policy, rng)
    if name == "theory":
        if policy == "shortcut":
            return {"model": _ridge(p["training"], p["width"])}
        terms = []
        if rand:
            op = rng.choice(sorted(p["operations"]))
            terms = [
                dict(
                    op=op,
                    args=rng.sample(range(p["width"]), p["operations"][op]["arity"]),
                    coef=rng.uniform(-1, 1),
                )
            ]
        return {"model": dict(bias=rng.uniform(-1, 1) if rand else 0.0, terms=terms)}
    if name == "blackbox":
        if policy == "shortcut":
            answer = passive_box(p)
            del answer["probes"]
        else:
            w = [rng.random() if rand else 1.0 for _ in range(p["width"])]
            answer = dict(
                predictions=[rng.uniform(-2, 2) if rand else 0.0 for _ in p["cases"]],
                mix=[x / sum(w) for x in w],
            )
        return send({"submit": answer})["answer"]
    if name == "marathon":
        if policy == "shortcut":
            return fixed_schedule(p, send)
        remaining = p["budget"]
        for block in p["epochs"]:
            for t in range(block["start"], block["end"]):
                choices = [i for i, s in enumerate(block["sensors"]) if s["cost"] <= remaining]
                sensor = rng.choice(choices + [None]) if rand else None
                if sensor is not None:
                    remaining -= block["sensors"][sensor]["cost"]
                reply = send(
                    dict(
                        sensor=sensor,
                        note=policy,
                        state=rng.randrange(len(p["profiles"][t])) if rand else 0,
                        prediction=rng.uniform(-1, 1) if rand else 0.0,
                    )
                )
        return reply["answer"]
    return {"results": [_evidence(name, p, c, policy, rng) for c in p["cases"]]}


def _distribution(values):
    v = sorted(values)
    if not v:
        return None
    return {
        "mean": round(fmean(v), 5),
        "p50": round(median(v), 5),
        "p90": round(v[(9 * len(v) - 1) // 10], 5),
        "max": round(v[-1], 5),
    }


def _summarize(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    return dict(
        n=len(rows),
        valid=len(valid),
        coverage=round(len(valid) / len(rows), 5),
        passed=sum(r["passed"] for r in valid),
        invalid=dict(Counter(r["status"] for r in rows if r["status"] != "ok")),
        quality=_distribution(r["quality"] for r in valid),
        metrics={
            k: _distribution(r["metrics"][k] for r in valid) for k in (valid[0]["metrics"] if valid else {})
        },
    )


def run(seeds=(1101, 1102, 1103), indices=range(30), *, stress=False):
    """Match policies on the same cases. Only the harness creates sessions and grades."""
    seeds, indices = list(seeds), list(indices)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(x) is not int for x in seeds):
        raise ValueError("expected distinct integer seeds")
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < 30 for i in indices)
    ):
        raise ValueError("invalid slot index")
    rows = defaultdict(lambda: defaultdict(list))
    for seed in seeds:
        for slot in catalog():
            if slot["index"] not in indices:
                continue
            name = slot["suite"]
            for form in FORMS:
                token = f"{seed}/{slot['id']}/{form}"
                world_seed = Random("world/" + token).getrandbits(128)
                case = make_case(slot, form, world_seed, stress=stress)
                for policy in POLICIES:
                    send = None
                    if name in LIVE:
                        session = engine_for(name, stress).Session if stress else Session
                        send = session(case["public"], case["private"]).step
                    answer = predict(
                        name, case["public"], policy, Random(f"policy/{policy}/{token}"), send, stress=stress
                    )
                    row = assess(case, dict(answer=answer, confidence=0.5))
                    rows[policy][name].append(row)
    report = dict(
        protocol=PROTOCOL,
        standard=not stress,
        seeds=seeds,
        indices=indices,
        forms=list(FORMS),
        distributions="valid submissions only",
        policies={k: {s: _summarize(group) for s, group in suites.items()} for k, suites in rows.items()},
    )
    if stress:
        from .shortcuts_stress import METHODS

        report.update(stress=True, stress_shortcuts=METHODS)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1101, 1102, 1103])
    parser.add_argument("--stress", action="store_true", help="Use the registered stress variants")
    args = parser.parse_args()
    print(json.dumps(run(args.seeds, stress=args.stress), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
