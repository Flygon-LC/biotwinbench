"""Check frozen chronic tissue dynamics against repeated human measurements."""

from dataclasses import asdict
from math import expm1, isclose, log1p
from statistics import fmean

from . import aging
from .aging_series import EVIDENCE, SERIES, SOURCES, SUPPLEMENT

MODES = ("original", "combined")
ORGANS = {"muscle": "musculoskeletal", "liver": "metabolic_hepatic"}
ANCHORS = {"muscle": ("young_mri", 14), "liver": ("donors_ct", 11)}
BASELINE = aging.SCENARIOS["baseline"]
YEAR = 365.25


def _birthdays(mode, ages, *, seed=42, arm="original"):
    """Same calendar, settings and starting state as aging.simulate."""
    _, state = aging._start(seed, arm)
    if mode == "combined":
        state.extend(aging.Feedback() * len(aging._OFFSETS))
    states = {}
    last = max(ages)
    for age in range(20, last + 1):
        if age in ages:
            states[age] = state
        if age < last:
            for k in range(12):
                state = aging._step(age + k / 12, state, 1 / 12, BASELINE, mode)
                aging._check(state)
    return states


def _tissue(state, organ):
    i = aging._OFFSETS[organ]
    return aging.Tissue(*state[i : i + aging._WIDTH])


def _trace(
    start, mode, age, organ, days, *, loss=0, vacant=False, delay=0, subdivisions=1
):
    """Integrate at most one day at a time. The final slots only sum fluxes."""
    state = [*start, 0.0, 0.0, 0.0]
    outputs = {}
    step = 1 / (YEAR * subdivisions)
    for tick in range(max(days) * subdivisions + 1):
        if tick == delay * subdivisions and loss:
            tissue = _tissue(state, organ)
            if vacant:
                amount = tissue.functional * loss
                tissue = tissue._replace(
                    functional=tissue.functional - amount, vacant=tissue.vacant + amount
                )
            else:
                tissue = aging.injure(tissue, loss)
            i = aging._OFFSETS[organ]
            state[i : i + aging._WIDTH] = tissue
        aging._check(state[:-3])
        if tick % subdivisions == 0 and tick // subdivisions in days:
            outputs[tick // subdivisions] = state
        if tick < max(days) * subdivisions:
            state = aging._step(
                age + tick * step, state, step, BASELINE, mode, ledger_organ=organ
            )
    return outputs


def _flows(start, end, organ):
    before, after = _tissue(start, organ), _tissue(end, organ)
    change = 100 * (
        (after.transient + after.persistent) - (before.transient + before.persistent)
    )
    arrest, removal, replacement = (100 * x for x in end[-3:])
    residual = change - (arrest - removal)
    if min(arrest, removal, replacement) < 0 or abs(residual) > 1e-10:
        raise ArithmeticError("Arrested-site ledger does not balance")
    return {
        "change_pp": change,
        "arrest_pp": arrest,
        "removal_pp": removal,
        "replacement_pp": replacement,
        "balance_error_pp": abs(residual),
    }


def _closed(post, later):
    """Both arguments are changes from baseline. Further decline stays negative."""
    return 100 * (1 - later / post)


def _controls(series):
    result = {}
    for tissue, (name, day) in ANCHORS.items():
        s = series[name]
        observed = _closed(s.deltas[0], s.deltas[1 + s.days.index(day)])
        result[tissue] = {
            "series": name,
            "day": day,
            "observed": observed,
            "tau_days": -day / log1p(-observed / 100),
        }
    return result


def _errors(points):
    eligible = [p for p in points if not p["anchor"]]

    def mae(key, scale=False):
        return fmean(
            abs(p["predictions"][key] - p["observed"]) * (p["deficit"] if scale else 1)
            for p in eligible
        )

    return {
        "visits": len(eligible),
        "mae_gap_points": {k: mae(k) for k in eligible[0]["predictions"]}
        if eligible
        else {},
        "mae_baseline_pp": {k: mae(k, True) for k in eligible[0]["predictions"]}
        if eligible
        else {},
    }


def _recovery(s, states, control, subdivisions):
    organ = ORGANS[s.tissue]
    direct = s.tissue == "liver"
    points = []
    for j, day in enumerate(s.days):
        point = {
            "day": day,
            "anchor": (s.id, day) == ANCHORS[s.tissue],
            "deficit": s.deficit,
            "observed": _closed(s.deltas[0], s.deltas[j + 1]),
            "predictions": {
                "flat": 0.0,
                "full": 100.0,
                "exponential": -100 * expm1(-day / control["tau_days"]),
            },
            "sensitivity": {},
            "flows": {},
        }
        if s.changes:
            point["visit_mean_observed"] = _closed(
                s.means[1] - s.means[0], s.means[j + 2] - s.means[0]
            )
        points.append(point)
    for mode in MODES:
        start = states[mode][s.age]
        gap = _tissue(start, organ).functional * s.deficit
        args = start, mode, s.age, organ, s.days
        peer = _trace(*args, subdivisions=subdivisions)
        for key, vacant in (("predictions", direct), ("sensitivity", not direct)):
            hit = _trace(
                *args, loss=s.deficit, vacant=vacant, subdivisions=subdivisions
            )
            for p in points:
                day = p["day"]
                remaining = (
                    _tissue(peer[day], organ).functional
                    - _tissue(hit[day], organ).functional
                )
                p[key][mode] = _closed(gap, remaining)
                if key == "predictions":
                    p["flows"][mode] = _flows(start, hit[day], organ)
    return {
        **asdict(s),
        "days": list(s.days),
        "means": list(s.means),
        "changes": list(s.changes),
        "tissue": s.tissue,
        "source": SOURCES[s.study].split("#")[0]
        if s.study == "Skiles"
        else SOURCES[s.study],
        "deficit": s.deficit,
        "allocation": "vacant" if direct else "stress_and_vacancy",
        "points": points,
        "errors": _errors(points),
    }


def _markers(series, states, subdivisions):
    # Fig. 5 contrasts are changes since PRE, including the disuse interval.
    # Moving the pulse to day 14 leaves the observation calendar unchanged.
    organ = ORGANS["muscle"]
    for mode in MODES:
        # Post hoc negative control: can natural drift give the same sign?
        drift = {}
        for group in ("young", "older"):
            age = series[group + "_i"].age
            start = states[mode][age]
            peer = _trace(start, mode, age, organ, (16, 21), subdivisions=subdivisions)
            drift[group] = {
                day - 14: _flows(start, state, organ)["change_pp"]
                for day, state in peer.items()
            }
        for timing, delay in (("onset", 0), ("end", 14)):
            for loss in ("measured", "equal"):
                samples = {}
                for group in ("young", "older"):
                    s = series[group + "_i"]
                    start = states[mode][s.age]
                    amount = s.deficit if loss == "measured" else 0.10
                    hit = _trace(
                        start,
                        mode,
                        s.age,
                        organ,
                        (16, 21),
                        loss=amount,
                        delay=delay,
                        subdivisions=subdivisions,
                    )
                    samples[group] = {
                        d - 14: _flows(start, y, organ) for d, y in hit.items()
                    }
                for day in (2, 7):
                    young, older = (samples[g][day] for g in ("young", "older"))
                    delta = older["change_pp"] - young["change_pp"]
                    yield {
                        "feedback": mode,
                        "timing": timing,
                        "loss": loss,
                        "day": day,
                        "observed": "higher",
                        "predicted": "tie"
                        if isclose(delta, 0, abs_tol=1e-12)
                        else "higher"
                        if delta > 0
                        else "lower",
                        "older_minus_young_pp": delta,
                        "uninjured_older_minus_young_pp": drift["older"][day]
                        - drift["young"][day],
                        "young": young,
                        "older": older,
                    }


def validate(*, subdivisions=1):
    """Run a retrospective, fixed-parameter check. No fitting of tissue rates."""
    if type(subdivisions) is not int or subdivisions not in (1, 2):
        raise ValueError("Use one or two steps per day")
    series = {s.id: s for s in SERIES}
    controls = _controls(series)
    states = {mode: _birthdays(mode, {s.age for s in SERIES}) for mode in MODES}
    rows = [_recovery(s, states, controls[s.tissue], subdivisions) for s in SERIES]
    # Never merge the extra intervention with the older MRI control.
    groups = {s.id if s.study == "Rejc" else s.study for s in SERIES}
    summaries = {
        k: _errors(
            [p for row in rows if k in (row["study"], row["id"]) for p in row["points"]]
        )
        for k in sorted(groups)
    }
    return {
        "scope": "Retrospective comparisons of published group measurements with synthetic functional sites. No individual or treatment inference.",
        "seed": 42,
        "arm": "original",
        "days_per_year": YEAR,
        "steps_per_day": subdivisions,
        "controls": controls,
        "series": rows,
        "summaries": summaries,
        "senescence": list(_markers(series, states, subdivisions)),
        "evidence": list(EVIDENCE),
        "supplement": SUPPLEMENT,
        "clearance": "Human clearance is unidentifiable from net marker changes. Integrated arrest, removal and replacement are simulator outputs per 100 sites.",
    }
