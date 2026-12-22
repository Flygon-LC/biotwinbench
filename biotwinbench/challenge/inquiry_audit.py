"""Deterministic recovery and negative controls for all inquiry protocols."""

from copy import deepcopy

from . import (
    inquiry,
    inquiry2,
    inquiry2_reference,
    inquiry3,
    inquiry3_reference,
    inquiry5,
    inquiry5_reference,
    inquiry_reference,
)

TRACKS = {
    inquiry.TRACK: (inquiry.Inquiry, inquiry_reference.solve),
    inquiry2.TRACK: (inquiry2.Inquiry2, inquiry2_reference.solve),
    inquiry3.TRACK: (inquiry3.Inquiry3, inquiry3_reference.solve),
    inquiry3.HARD_TRACK: (inquiry3.Inquiry4, inquiry3_reference.solve),
    inquiry5.TRACK: (inquiry5.Inquiry5, inquiry5_reference.solve),
}


def reference(lab, solve):
    return solve(lab.packet(), lambda rows: lab.step({"run": rows}))


def _probes(lab, action):
    # Change one thing at a time. Even perfect parameters cannot replace evidence.
    v2 = isinstance(lab, inquiry2.Inquiry2)
    model = action["model"]
    if isinstance(lab, inquiry5.Inquiry5):
        empty = deepcopy(lab)
        empty.runs.clear()
        yield "no_active_evidence", empty, action
        wrong = deepcopy(action)
        wrong["model"]["bits"][0] ^= 1
        yield "wrong_reset_display", lab, wrong
        redirected = deepcopy(action)
        target = model["next"][0][0]
        redirected["model"]["next"][0][0] = (target + 1) % len(model["bits"])
        yield "redirected_edge", lab, redirected
        lie = deepcopy(action)
        lie["forecast"][0][0] ^= 1
        yield "wrong_forecast", lab, lie
        for name, tests in (
            ("repeated_test", [action["tests"][0]] * inquiry5.TESTS),
            ("weak_design", [[0] * (inquiry5.HORIZON - 2) + [j // 3, j % 3]
                             for j in range(inquiry5.TESTS)]),
        ):
            forecast = [inquiry5._trace(model, w) for w in tests]
            yield name, lab, {**action, "tests": tests, "forecast": forecast}
        return
    if isinstance(lab, inquiry3.Inquiry3):
        wrong = deepcopy(action)
        wrong["forecast"][0][0] += 0.1
        yield "bad_forecast", lab, wrong
        no_evidence = deepcopy(lab)
        no_evidence.runs = []
        yield "no_active_evidence", no_evidence, action
        yield "repeated_test", lab, {**action, "tests": [action["tests"][0]] * 4}
        for key in ("on", "off"):
            alt = model[key] + (1 if model[key] < inquiry3.LIMIT else -1)
            yield "adjacent_" + key, lab, {**action, "model": {**model, key: alt}}
        zero = {**model, "branches": [[0] * 11] * 2}
        yield "relay_only", lab, {**action, "model": zero}
        other = next(inquiry3._rivals(model))
        yield "passive_equivalent", lab, {**action, "model": other}
        return
    if v2:
        other = next(inquiry2._rivals(model))
        yield "wrong_forecast", lab, {**action, "forecast": [100, 100, 100]}
        yield "no_order_test", lab, {**action, "tests": [action["tests"][0]] * 3}
        early = deepcopy(lab)
        early.runs = early.runs[:6]
        yield "unbracketed", early, action
        cut = model["cut"] + (1 if model["cut"] < inquiry2.LIMIT else -1)
        yield "adjacent_cut", lab, {**action, "model": {**model, "cut": cut}}
    else:
        other = {**model, "lag": model["lag"] % 3 + 1}
        yield "duplicate_witness", lab, {**action, "witness": [0, 0]}
    yield (
        "constant_zero",
        lab,
        {**action, "model": {**model, "branches": [[0] * inquiry.WIDTH] * 2}},
    )
    # This alternative explains every passive trace exactly.
    yield "passive_equivalent", lab, {**action, "model": other}


def _device_diagnostics(counts, lab, seed):
    # Isolate the test designer. Give both designs the exact same device,
    # perfect forecasts and all the reference learner's active observations.
    rng = inquiry5._rng(seed, "random-tests")
    tests = [[rng.randrange(3) for _ in range(inquiry5.HORIZON)]
             for _ in range(inquiry5.TESTS)]
    forecast = [inquiry5._trace(lab._model, w) for w in tests]
    result = deepcopy(lab).step({"model": lab._model, "tests": tests, "forecast": forecast})
    stats = counts.setdefault("design_comparison", {
        "reference_runs": 0,
        "random_test_sets": 0,
        "random_passes_with_known_device": 0,
        "random_undetected_alternatives": 0,
    })
    stats["reference_runs"] += len(lab.runs)
    stats["random_test_sets"] += 1
    stats["random_passes_with_known_device"] += int(result["passed"])
    stats["random_undetected_alternatives"] += result["undetected_alternatives"]


def audit_inquiry():
    report = {"episodes_per_track": 50, "tracks": {}, "failures": []}
    for track, (factory, solve) in TRACKS.items():
        counts = {
            "reference_passes": 0,
            "negative_control_passes": {},
            "negative_control_attempts": {},
        }
        report["tracks"][track] = counts
        for i in range(report["episodes_per_track"]):
            seed = f"calibration-{i}"
            lab = factory(seed)
            action = reference(lab, solve)
            if track == inquiry5.TRACK:
                _device_diagnostics(counts, lab, seed)
            for name, state, candidate in _probes(lab, action):
                result = deepcopy(state).step(candidate)
                attempts = counts["negative_control_attempts"]
                attempts[name] = attempts.get(name, 0) + 1
                passes = counts["negative_control_passes"]
                passes[name] = passes.get(name, 0) + int(result["passed"])
                if result["passed"] or (
                    name == "passive_equivalent" and result["checks"]["generalization"]
                ):
                    report["failures"].append([track, i, name])
            if lab.step(action)["passed"]:
                counts["reference_passes"] += 1
            else:
                report["failures"].append([track, i, "reference"])
    return report
