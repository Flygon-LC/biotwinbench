"""Transfer the fixed assay relationship to earlier clinical landmarks."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_progression as sim

from . import assay, expression, sources
from . import evaluate as ev

PLAN = "f7903910154d7f165265a80dfea0b498251b6f418d3de654684cefa25e9e89c2"
KEYS = (
    "clinical",
    "proliferation",
    "control",
    "linked",
    "rna_damage",
    "score_damage",
    "activity",
    "activity_damage",
)


def match(names, x, mki, score, rng):
    means = x.mean(axis=0)
    sd = x.std(axis=0)
    good = (
        (sd > 1e-10)
        & np.isfinite(means)
        & np.array([k not in expression.EXCLUDE for k in names])
    )
    i = names.index("TERT")
    d = (means - means[i]) ** 2 / means[good].var() + (sd - sd[i]) ** 2 / sd[good].var()
    z = (mki - mki.mean()) / mki.std()
    corr = z @ x / len(x) / np.where(sd > 0, sd, 1)
    gap = np.abs(corr - np.corrcoef(score, mki)[0, 1])
    if good.sum() < 250 or not (
        np.isfinite(d[good]).all() and np.isfinite(gap[good]).all()
    ):
        raise ValueError("Matching failed")
    first = np.argsort(np.where(good, d, np.inf), kind="stable")[:250]
    second = np.argsort(np.where(good, gap, np.inf), kind="stable")[:250]
    for _ in range(100):
        second = rng.permutation(second)
        if not np.any(first == second):
            return first, second
    raise ValueError("Invalid pairs")


def placebo(data, weights, names, x, real):
    sites, c, a, y = data
    f = sim.folds(sites)
    rng = np.random.default_rng(974)
    pred = np.zeros((len(y), 250))
    for j in range(5):
        train = np.flatnonzero(f != j)
        test = np.flatnonzero(f == j)
        first, second = match(names, x[train], a[train, 4], a[train, 10], rng)
        raw = x[:, np.r_[first, second]]
        raw = np.where(np.isfinite(raw), raw, np.median(raw[train], axis=0))
        scaled = np.zeros_like(raw)
        for group in sorted(set(c)):
            mask = c == group
            scaled[mask] = sim.calibrated(raw[train[mask[train]]], raw[mask])
        val = scaled[:, :250] * weights[0] + scaled[:, 250:] * weights[1]
        base = sim.design(c, a, train)["control"]
        damage = base[:, -6:-3].mean(axis=1)
        for t in range(250):
            design = np.c_[base, val[:, t], val[:, t] * damage]
            p, _ = sim.solve(design, y, train, test)
            pred[test, t] = np.clip(p, 0, 1)
    errors = np.mean((pred - y[:, None]) ** 2, axis=0)
    return {
        "count": int(np.sum(errors <= real + 1e-12)),
        "brier_quantiles": np.quantile(errors, [0.025, 0.5, 0.975]).tolist(),
    }


def select(records, day=730):
    k, c, a, _ = records
    know = (a[:, 13] == 1) | (a[:, 14] >= day)
    types, n = np.unique(c[(a[:, 13] == 1) | (a[:, 14] >= 730)], return_counts=True)
    keep = know & np.isin(c, types[n >= 30])
    y = ((a[:, 13] == 1) & (a[:, 14] <= day)).astype(float)
    return (np.array([s[5:7] for s in k[keep]]), c[keep], a[keep, :13], y[keep]), keep


def compare(data, w, full=False):
    sites, c, _, y = data
    p, _ = ev.predict(data, KEYS, weights=w)
    gain = {k: ev.gain(y, x, p[KEYS[-1]]) for k, x in p.items() if k != KEYS[-1]}
    result = {
        "n": len(y),
        "events": int(y.sum()),
        "sites": len(set(sites)),
        "diseases": {str(t): int(sum(c == t)) for t in sorted(set(c))},
        "scores": {k: ev.metrics(y, x) for k, x in p.items()},
        "gain": gain,
    }
    if full:
        result["omit"] = {
            str(t): ev.gain(y[c != t], p["control"][c != t], p[KEYS[-1]][c != t])
            for t in sorted(set(c))
        }
        tune, _ = ev.predict(data, ("control", KEYS[-1]), None, weights=w)
        result["tuned"] = ev.gain(y, tune["control"], tune[KEYS[-1]])
        result["uncertainty"] = ev.intervals(data, p, KEYS, weights=w)
    return result


def run(folder, download):
    if sha256((ev.HERE / "MATRIX.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    primary, alt = assay.load_panels(folder, download)
    w = sim.enzyme_weights(primary)
    records = sources.load(folder, download, 180)
    data, keep = select(records)
    main = compare(data, w, True)
    tests = {
        "matrix": PLAN,
        "plans": assay.PLANS,
        "counts": records[-1],
        "weights": w.tolist(),
        "main": main,
        "one": compare(select(records, 365)[0], w),
        "three": compare(select(records, 1095)[0], w),
        "alternative": compare(data, sim.enzyme_weights(alt)),
        "late": compare(ev.select(sources.load(folder, download))[0], w),
    }
    names, x = expression.read(folder, records[0][keep], download)
    panel = x[:, [names.index(g) for g in expression.PANEL]]
    if not np.isfinite(panel).all():
        raise ValueError("Missing panel")
    p, _ = ev.predict(data, ("panel", "panel_activity"), weights=w, extra=panel)
    main["panel"] = ev.gain(data[-1], p["panel"], p["panel_activity"])
    main["placebo"] = placebo(
        data, w, names, x, main["scores"]["activity_damage"]["brier"]
    )
    u = main["uncertainty"]
    tests["met"] = bool(
        main["gain"]["control"] >= 2
        and main["scores"]["activity_damage"]["auc"] > main["scores"]["control"]["auc"]
        and min(u[t]["control"][0] for t in ("fixed", "refit")) > 0
        and min(main["gain"][k] for k in ("clinical", "rna_damage", "score_damage")) > 0
        and min(main["tuned"], main["panel"], *main["omit"].values()) > 0
        and main["placebo"]["count"] < 12.5
    )
    tests["interaction"] = tests["met"] and u["refit"]["activity"][0] > 0
    return tests


if __name__ == "__main__":
    ev.cli(run, "bridge.json")
