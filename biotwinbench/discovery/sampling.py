"""How strict is FutureBioBench under a hypothetical absence of distribution shift?"""

import argparse
import gzip
import json
from math import tanh
from pathlib import Path
from random import Random
from statistics import fmean

from .cohorts import _cohort, _MARKERS, _quantile, evaluate


def _project(public, earlier):
    spec = public["index"]
    features = [_MARKERS.index(name) for name in spec["markers"]]
    result = []
    for age, sex, values in earlier:
        z = [
            (values[j] - m) / s for j, m, s in zip(features, spec["historical_mean"], spec["historical_sd"])
        ]
        value = sum(v * w for v, w in zip(z, spec["coefficients"]))
        if len(z) == 3:
            value += 0.3 * tanh(z[1] * z[2])
        group = 2 * int(age >= public["age_boundary"]) + int(sex == "M")
        result.append((group, value))
    return result


def _reference(public, rows):
    cells = [[] for _ in range(4)]
    for group, value in rows:
        cells[group].append(value)
    if not all(cells):
        raise ValueError("Missing stratum in resample")

    def summary(mix):
        ordered = sorted((v, w / len(c)) for c, w in zip(cells, mix) for v in c)
        return [
            sum(v * w for v, w in ordered) / sum(mix),
            _quantile(ordered, 0.5),
            _quantile(ordered, public["alpha"]),
            sum(w for v, w in ordered if v > public["threshold"]) / sum(mix),
        ]

    return dict(prediction=summary(public["regular_mix"]), generalization=summary(public["shifted_mix"]))


def audit(cases, *, draws=250, seed=127):
    """Use the same resampled units for every task in a draw to retain dependence."""
    if not cases or draws < 1:
        raise ValueError("Need cases and at least one draw")
    source = _cohort(True)
    projected = [_project(p, source) for p, _ in cases]
    rng = Random(seed)
    counts = []
    means = []
    for _ in range(draws):
        sample = rng.choices(range(len(source)), k=180)
        passed = 0
        quality = []
        for (public, scales), rows in zip(cases, projected):
            key = dict(reference=_reference(public, (rows[i] for i in sample)), scales=scales)
            metrics = evaluate(public, key, public["historical_mixtures"])
            q = fmean(metrics.values())
            quality.append(q)
            passed += int(q >= 0.8 and min(metrics.values()) >= 0.6)
        counts.append(passed)
        means.append(fmean(quality))
    ordered = sorted(counts)
    return dict(
        scenario="180 iid draws with replacement from the earlier 600, no drift or perturbation",
        seed=seed,
        draws=draws,
        tasks_per_draw=len(cases),
        carry_forward_pass_rate=fmean(counts) / len(cases),
        mean_quality=fmean(means),
        central_90_pass_counts=[ordered[int(q * (draws - 1))] for q in (0.05, 0.95)],
        draws_meeting_suite_floor=sum(c >= 0.3 * len(cases) for c in counts),
        pass_counts=counts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with gzip.open(args.archive / "retired.json.gz", "rb") as stream:
        raw = stream.read((64 << 20) + 1)
    if len(raw) > 64 << 20:
        parser.error("Oversize archive")
    archive = json.loads(raw)
    cases = []
    for i in range(1, 31):
        for form in "AB":
            name = f"future-{i:02}-{form}.json"
            cases.append((archive["round/public/" + name], archive["round/private/" + name]["scales"]))
    print(json.dumps(audit(cases), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
