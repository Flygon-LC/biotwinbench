"""Delayed-entry risk comparisons using partial follow-up within test sites."""

from hashlib import sha256

import numpy as np
from scipy.special import logsumexp

from biotwinbench.simulators import telomere_progression as sim

from . import assay, expression, sources
from . import evaluate as ev

PLAN = "05420d405423780fbd247a4bc5662ea04719844311b4a2cf57b1013df9e38576"
BASIC = ("clinical", "control", "activity", "activity_damage")
MORE = ("rna_damage", "score_damage", "panel", "panel_activity", "clinical_activity")


def cohort(raw, death=False, early=False):
    ids, c, a, _ = raw
    groups, num = np.unique(c, return_counts=True)
    keep = np.isin(c, groups[num >= 50])
    if early:
        keep &= (a[:, 3] >= 0) & (a[:, 3] <= 180)
    entry = np.maximum(a[:, 3], 0)
    status, stop = a[:, 15:17].T if death else a[:, 13:15].T
    keep &= (status >= 0) & (stop > entry)
    sites = np.array([s[5:7] for s in ids])
    return (
        sites[keep],
        c[keep],
        a[keep, :13],
        entry[keep],
        stop[keep],
        status[keep],
    ), keep


def score_events(pred, case, risk):
    return (
        logsumexp(np.where(risk, pred, -np.inf), axis=1)
        - np.log(risk.sum(axis=1))
        - pred[case]
    )


def run_folds(
    data, w, *, penalty=0.03, rep=None, end=1095, panel=None, rng=None, detail=False
):
    site, c, a, entry, stop, status = data
    f = sim.folds(site)
    ix = np.arange(len(c)) if rep is None else rep
    keys = BASIC if panel is None else BASIC + MORE
    total = []
    concord = []
    disease = []
    placebo = []
    for j in range(5):
        train = ix[f[ix] != j]
        test = ix[f[ix] == j]
        if not len(test):
            continue

        def risk(rows):
            return sim.risk_sets(c[rows], entry[rows], stop[rows], status[rows], end)

        case, eligible = risk(test)
        if not len(case):
            continue
        outcome, risk_train = risk(train)
        # Exclude disease intercepts and stage-by-disease products here.
        # Risk sets already stratify comparisons by disease.
        d = sim.design(c, a, train, panel, w)
        offset = d["clinical"].shape[1]
        d["clinical_activity"] = np.c_[d["clinical"], d["activity"][:, -1]]
        wins = eligible & (stop[test] > stop[test[case], None])
        disease.extend(c[test[case]])
        losses = []
        correct = []
        for key in keys:
            x = np.c_[d[key][:, :4], d[key][:, offset - 4 :]]
            coef = sim.fit_risk(x[train], outcome, risk_train, penalty)
            z = x[test] @ coef
            losses.append(score_events(z, case, eligible))
            if detail:
                diff = z[case, None] - z
                correct.append(
                    np.sum(((diff > 1e-10) + 0.5 * (abs(diff) <= 1e-10)) * wins)
                )
            if rng is not None and key == "activity_damage":
                # Shuffle only activity. Damage stays attached to its own record.
                damage = d["control"][test, -6:-3].mean(axis=1)
                values = x[test, -2]
                permuted = np.tile(values, (499, 1))
                for group in sorted(set(c[test])):
                    for stage in range(1, 5):
                        m = (a[test, 0] == stage) & (c[test] == group)
                        if not m.any():
                            continue
                        permuted[:, m] = rng.permuted(permuted[:, m], axis=1)
                risk_new = z + (permuted - values) * (coef[-2] + coef[-1] * damage)
                placebo.append(
                    np.stack([score_events(t, case, eligible) for t in risk_new])
                )
        total.append(np.column_stack(losses))
        if detail:
            concord.append([*correct, int(wins.sum())])
    err = np.vstack(total)
    losses = dict(zip(keys, err.mean(axis=0), strict=True))
    gain = {
        k: t - losses["activity_damage"]
        for k, t in losses.items()
        if k != "activity_damage"
    }
    if not detail:
        return gain
    disease = np.array(disease)
    cc = np.sum(concord, axis=0)
    out = {
        "n": len(c),
        "sites": len(set(site)),
        "events": int(((status == 1) & (stop <= end)).sum()),
        "scored": len(err),
        "pairs": int(cc[-1]),
        "loss": losses,
        "gain": gain,
        "concordance": dict(zip(keys, cc[:-1] / cc[-1], strict=True)),
    }
    if panel is not None:
        out["panel_gain"] = losses["panel"] - losses["panel_activity"]
        del gain["panel"]
        del gain["panel_activity"]
    if rng is not None:
        null = np.hstack(placebo).mean(axis=1)
        out["shuffle"] = (1 + np.sum(null <= losses["activity_damage"] + 1e-12)) / 500
        out["diseases"] = {str(g): int(sum(c == g)) for g in sorted(set(c))}
        out["omit"] = {
            str(g): dict(
                zip(
                    keys[:2],
                    (err[disease != g, :2] - err[disease != g, [3]][:, None]).mean(
                        axis=0
                    ),
                    strict=True,
                )
            )
            for g in sorted(set(c))
        }
    return out


def bootstrap(data, w):
    rng = np.random.default_rng(774)
    sites, c, *_ = data
    f = sim.folds(sites)
    unique, pos = np.unique(sites, return_inverse=True)
    results = []
    for i in range(1000):
        counts = rng.multinomial(len(unique), np.ones(len(unique)) / len(unique))
        sample = np.repeat(np.arange(len(pos)), counts[pos])
        if any(len(set(f[sample][c[sample] == g])) < 2 for g in set(c)):
            continue
        results.append(run_folds(data, w, rep=sample))
        if len(results) == 500:
            break
    if len(results) < 500:
        raise ValueError("Insufficient valid draws")
    return {
        "attempts": i + 1,
        "ranges": {
            k: np.quantile([a[k] for a in results], [0.025, 0.975]).tolist()
            for k in results[0]
        },
    }


def run(folder, download):
    if sha256((ev.HERE / "FOLLOWUP.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    raw = sources.load(folder, download, entry=True)
    data, keep = cohort(raw)
    w = sim.enzyme_weights(assay.load_panels(folder, download)[0])
    names, x = expression.read(folder, raw[0][keep], download)
    panel = x[:, [names.index(g) for g in expression.PANEL]]
    if not np.isfinite(panel).all():
        raise ValueError("Missing panel")
    a = run_folds(data, w, panel=panel, rng=np.random.default_rng(963), detail=True)
    a["uncertainty"] = bootstrap(data, w)
    out = {"plan": PLAN, "counts": raw[-1], "main": a}
    for name, group, day in [
        ("one", data, 365),
        ("two", data, 730),
        ("death", cohort(raw, death=True)[0], 1095),
        ("early", cohort(raw, early=True)[0], 1095),
    ]:
        out[name] = run_folds(group, w, end=day, detail=True)
    a["penalties"] = {str(p): run_folds(data, w, penalty=p) for p in [0.003, 0.3]}
    bounds = a["uncertainty"]["ranges"]
    out["met"] = bool(
        a["panel_gain"] > 0
        and a["shuffle"] < 0.025
        and all(
            a["gain"][k] >= 0.01
            and bounds[k][0] > 0
            and a["concordance"]["activity_damage"] > a["concordance"][k]
            and min(v[k] for v in [*a["penalties"].values(), *a["omit"].values()]) > 0
            for k in ("clinical", "control")
        )
    )
    out["interaction"] = out["met"] and bounds["activity"][0] > 0
    return out


if __name__ == "__main__":
    ev.cli(run, "followup.json")
