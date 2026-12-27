"""Execute the locked three-laboratory division-and-telomerase gate evaluation."""

import argparse
import itertools
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_gate as m

from .sources import read

HERE = Path(__file__).resolve().parent
PLAN = "696b8e061b65f28bc2f16be28f6b4f075ad2fcb275de03b62398d48177f99e9d"

STURM_MODELS = (
    "gated_division",
    "ungated_division",
    "calendar_drift",
    "passage_drift",
    "statistical_ridge",
    "repeat_last",
    "repeat_average",
    "own_trend",
)


def pct_gain(ref_mse, model_mse):
    if ref_mse <= 0:
        raise ValueError("Zero reference error")
    return 100.0 * (1.0 - model_mse / ref_mse)


def outcome_value(point, assay):
    # point = [day, passage, pdl, dnamtl, pcdnamtl, ts]
    if assay == "dnamtl":
        return point[3]
    if assay == "pcdnamtl":
        return point[4]
    if assay == "log_ts":
        return math.log(point[5])
    raise ValueError(f"Unknown assay {assay}")


def learn_sturm_rates(trajectories, assay="dnamtl", line_weights=None):
    lw = {} if line_weights is None else line_weights
    div_c, div_y, div_w = [], [], []
    all_div_c, all_div_y, all_div_w = [], [], []
    cal_c, cal_y, cal_w = [], [], []
    pas_c, pas_y, pas_w = [], [], []
    ages = []
    age_w = []

    for tr in trajectories:
        w = float(lw.get(tr["line"], 1.0))
        if w <= 0:
            continue
        pts = tr["points"]
        p0 = pts[0]
        l0 = outcome_value(p0, assay)
        if tr["age"] is not None:
            ages.append(tr["age"])
            age_w.append(w)
        for pk in pts[1:]:
            dy = outcome_value(pk, assay) - l0
            dd = pk[2] - p0[2]
            dt = pk[0] - p0[0]
            dp = pk[1] - p0[1]
            all_div_c.append(dd)
            all_div_y.append(dy)
            all_div_w.append(w)
            cal_c.append(dt)
            cal_y.append(dy)
            cal_w.append(w)
            pas_c.append(dp)
            pas_y.append(dy)
            pas_w.append(w)
            if tr["tert"] == 0:
                div_c.append(dd)
                div_y.append(dy)
                div_w.append(w)

    mean_age = float(np.average(ages, weights=age_w)) if ages else 0.0
    return {
        "beta_div": m.fit_rate(div_c, div_y, div_w),
        "beta_all_div": m.fit_rate(all_div_c, all_div_y, all_div_w),
        "beta_cal": m.fit_rate(cal_c, cal_y, cal_w),
        "beta_pas": m.fit_rate(pas_c, pas_y, pas_w),
        "mean_age": mean_age,
    }


def ridge_rows(trajectories, assay, mean_age):
    x_list, y_list, donors, tw = [], [], [], []
    for tr in trajectories:
        pts = tr["points"]
        p1, p2 = pts[0], pts[1]
        l1, l2 = outcome_value(p1, assay), outcome_value(p2, assay)
        age = mean_age if tr["age"] is None else tr["age"]
        future = pts[2:]
        weight = 1.0 / len(future)
        for pk in future:
            lk = outcome_value(pk, assay)
            x_list.append(
                [l2, l2 - l1, pk[0] - p2[0], pk[1] - p2[1], age, tr["female"]]
            )
            y_list.append(lk - l2)
            donors.append(tr["line"])
            tw.append(weight)
    return (
        np.asarray(x_list, float),
        np.asarray(y_list, float),
        donors,
        np.asarray(tw, float),
    )


def evaluate_sturm(trajectories, assay="dnamtl", line_weights=None):
    lines = sorted({t["line"] for t in trajectories})
    lw = {ln: 1.0 for ln in lines} if line_weights is None else line_weights

    traj_mse = {
        k: []
        for k in (*STURM_MODELS, "single_anchor_gated", "known_division_diagnostic")
    }
    traj_mae = {
        k: []
        for k in (*STURM_MODELS, "single_anchor_gated", "known_division_diagnostic")
    }
    traj_meta = []
    obs_sq = {k: 0.0 for k in STURM_MODELS}
    obs_w_total = 0.0
    fold_rates = []

    for held in lines:
        if lw.get(held, 0.0) <= 0:
            continue
        train_w = {ln: (0.0 if ln == held else lw.get(ln, 0.0)) for ln in lines}
        if sum(1 for v in train_w.values() if v > 0) < 2:
            raise ValueError("Need at least two distinct training lines")
        rates = learn_sturm_rates(trajectories, assay, train_w)
        fold_rates.append(rates["beta_div"])

        train_trajs = [t for t in trajectories if train_w[t["line"]] > 0]
        held_trajs = [t for t in trajectories if t["line"] == held]
        xt, yt, dt, twt = ridge_rows(train_trajs, assay, rates["mean_age"])
        best_p, rw_t = m.tune_donor_ridge(xt, yt, dt, twt, train_w)

        for tr in held_trajs:
            pts = tr["points"]
            p1, p2 = pts[0], pts[1]
            l1, l2 = outcome_value(p1, assay), outcome_value(p2, assay)
            future = pts[2:]
            ft = np.array([p[0] for p in future], float)
            fp = np.array([p[1] for p in future], float)
            fd_actual = np.array([p[2] - p2[2] for p in future], float)
            yk = np.array([outcome_value(p, assay) for p in future], float)

            fd_hat, _ = m.project_divisions(
                p1[0], p2[0], p1[2], p2[2], ft, arrested=tr["arrested"]
            )
            d12 = max(0.0, p2[2] - p1[2])
            t12 = p2[0] - p1[0]
            p12 = p2[1] - p1[1]

            age = rates["mean_age"] if tr["age"] is None else tr["age"]
            xe = np.column_stack(
                [
                    np.full(len(future), l2),
                    np.full(len(future), l2 - l1),
                    ft - p2[0],
                    fp - p2[1],
                    np.full(len(future), age),
                    np.full(len(future), tr["female"]),
                ]
            )
            ridge_pred = l2 + m.ridge_fit_predict(xt, yt, xe, best_p, rw_t)

            preds = {
                "gated_division": m.forecast_trajectory(
                    l1, l2, d12, fd_hat, rates["beta_div"], tr["tert"], True
                ),
                "ungated_division": m.forecast_trajectory(
                    l1, l2, d12, fd_hat, rates["beta_div"], 0, True
                ),
                "calendar_drift": m.forecast_trajectory(
                    l1, l2, t12, ft - p2[0], rates["beta_cal"], 0, True
                ),
                "passage_drift": m.forecast_trajectory(
                    l1, l2, p12, fp - p2[1], rates["beta_pas"], 0, True
                ),
                "statistical_ridge": ridge_pred,
                "repeat_last": np.full(len(future), l2),
                "repeat_average": np.full(len(future), 0.5 * (l1 + l2)),
                "own_trend": l2 + ((l2 - l1) / t12) * (ft - p2[0]),
                "single_anchor_gated": m.forecast_trajectory(
                    l1, l2, d12, fd_hat, rates["beta_div"], tr["tert"], False
                ),
                "known_division_diagnostic": m.forecast_trajectory(
                    l1,
                    l2,
                    d12,
                    np.maximum(0.0, fd_actual),
                    rates["beta_div"],
                    tr["tert"],
                    True,
                ),
            }

            w_hold = float(lw[held])
            traj_meta.append(
                (tr["line"], tr["tert"], tr["arrested"], w_hold, len(future))
            )
            obs_w_total += w_hold * len(future)
            for name, pred in preds.items():
                diff = pred - yk
                traj_mse[name].append(float(np.mean(diff**2)))
                traj_mae[name].append(float(np.mean(np.abs(diff))))
                if name in obs_sq:
                    obs_sq[name] += w_hold * float(np.sum(diff**2))

    weights_tr = np.array([m_item[3] for m_item in traj_meta], float)
    summary = {}
    for name, mse_vals in traj_mse.items():
        mses = np.array(mse_vals, float)
        maes = np.array(traj_mae[name], float)
        t_mse = float(np.average(mses, weights=weights_tr))
        t_mae = float(np.average(maes, weights=weights_tr))
        # Equal-line average
        line_mses = []
        line_w = []
        for ln in lines:
            w = lw.get(ln, 0.0)
            if w <= 0:
                continue
            idx = [i for i, mt in enumerate(traj_meta) if mt[0] == ln]
            line_mses.append(float(np.mean(mses[idx])))
            line_w.append(w)
        summary[name] = {
            "traj_mse": t_mse,
            "traj_rmse": float(math.sqrt(t_mse)),
            "traj_mae": t_mae,
            "line_mse": float(np.average(line_mses, weights=line_w)),
            "pooled_obs_mse": float(obs_sq[name] / obs_w_total)
            if name in obs_sq
            else None,
        }

    # Regime breakdown on trajectory MSE
    regimes = {}
    for label, pred_fn in [
        ("arrested_contact_inhibition", lambda mt: mt[2]),
        ("telomerase_positive_hek293", lambda mt: mt[1] == 1),
        ("dividing_primary_tert_negative", lambda mt: (mt[1] == 0) and (not mt[2])),
    ]:
        idx = [i for i, mt in enumerate(traj_meta) if pred_fn(mt)]
        if idx:
            regimes[label] = {
                "n_trajectories": len(idx),
                "mse": {
                    k: float(np.mean([traj_mse[k][i] for i in idx]))
                    for k in STURM_MODELS
                },
            }

    g_mse = summary["gated_division"]["traj_mse"]
    gains = {
        k: float(pct_gain(summary[k]["traj_mse"], g_mse))
        for k in STURM_MODELS
        if k != "gated_division"
    }
    return {
        "n_lines": sum(1 for ln in lines if lw.get(ln, 0.0) > 0),
        "n_trajectories": len(traj_meta),
        "n_forecasts": sum(mt[4] for mt in traj_meta),
        "fold_beta_div_range": [float(min(fold_rates)), float(max(fold_rates))],
        "scores": summary,
        "gains": gains,
        "regimes": regimes,
    }


def evaluate_gse268145(gse268, beta_div, beta_all_div, scale=None, stage_weights=None):
    cov = gse268["coverage"] if scale is None else float(scale)
    eff_beta = beta_div * cov
    eff_all = beta_all_div * cov
    trajs = gse268["trajectories"]
    models = (
        "gated_division",
        "ungated_division",
        "unconditional_drift",
        "repeat_last",
        "repeat_average",
        "own_trend",
        "single_anchor_gated",
    )
    per_traj = {}
    t_mses = {k: [] for k in models}
    t_maes = {k: [] for k in models}

    for t_idx, tr in enumerate(trajs):
        pts = tr["points"]
        p1, p2 = pts[0], pts[1]
        future = pts[2:]
        fp = np.array([p[0] - p2[0] for p in future], float)
        yk = np.array([p[1] for p in future], float)
        d12 = p2[0] - p1[0]
        sw = (
            np.ones(len(future), float)
            if stage_weights is None
            else np.asarray(stage_weights[t_idx], float)
        )
        sw = sw / np.sum(sw)

        preds = {
            "gated_division": m.forecast_trajectory(
                p1[1], p2[1], d12, fp, eff_beta, tr["tert"], True
            ),
            "ungated_division": m.forecast_trajectory(
                p1[1], p2[1], d12, fp, eff_beta, 0, True
            ),
            "unconditional_drift": m.forecast_trajectory(
                p1[1], p2[1], d12, fp, eff_all, 0, True
            ),
            "repeat_last": np.full(len(future), p2[1]),
            "repeat_average": np.full(len(future), 0.5 * (p1[1] + p2[1])),
            "own_trend": p2[1] + ((p2[1] - p1[1]) / d12) * fp,
            "single_anchor_gated": m.forecast_trajectory(
                p1[1], p2[1], d12, fp, eff_beta, tr["tert"], False
            ),
        }
        per_traj[tr["id"]] = {"n_future": len(future), "mse": {}, "mae": {}}
        for name, pred in preds.items():
            diff = pred - yk
            mse = float(np.sum(sw * (diff**2)))
            mae = float(np.sum(sw * np.abs(diff)))
            per_traj[tr["id"]]["mse"][name] = mse
            per_traj[tr["id"]]["mae"][name] = mae
            t_mses[name].append(mse)
            t_maes[name].append(mae)

    scores = {
        k: {
            "traj_mse": float(np.mean(t_mses[k])),
            "traj_rmse": float(math.sqrt(np.mean(t_mses[k]))),
            "traj_mae": float(np.mean(t_maes[k])),
        }
        for k in models
    }
    g_mse = scores["gated_division"]["traj_mse"]
    gains = {
        k: float(pct_gain(scores[k]["traj_mse"], g_mse))
        for k in models
        if k != "gated_division"
    }

    # All C(4, 2) = 6 gate assignments
    gate_mse = []
    for tert_pair in itertools.combinations(range(4), 2):
        ms = []
        for idx, tr in enumerate(trajs):
            pts = tr["points"]
            p1, p2 = pts[0], pts[1]
            future = pts[2:]
            fp = np.array([p[0] - p2[0] for p in future], float)
            yk = np.array([p[1] for p in future], float)
            gate = 1 if idx in tert_pair else 0
            pred = m.forecast_trajectory(
                p1[1], p2[1], p2[0] - p1[0], fp, eff_beta, gate, True
            )
            ms.append(float(np.mean((pred - yk) ** 2)))
        gate_mse.append((tert_pair == (2, 3), float(np.mean(ms))))
    actual_gate_mse = next(val for is_true, val in gate_mse if is_true)
    rank = 1 + sum(
        1
        for is_true, val in gate_mse
        if (not is_true) and val <= actual_gate_mse + 1e-12
    )

    # Extreme-horizon DeepSen PDL 104 sensitivity from Primary_A and Primary_B prefixes
    deep = gse268["deep_senescence"]
    deep_errs = {}
    for name_m in ("gated_division", "repeat_average"):
        sq = []
        for tr in trajs[:2]:
            p1, p2 = tr["points"][0], tr["points"][1]
            if name_m == "gated_division":
                pred = m.forecast_trajectory(
                    p1[1],
                    p2[1],
                    p2[0] - p1[0],
                    [deep["pdl"] - p2[0]],
                    eff_beta,
                    0,
                    True,
                )[0]
            else:
                pred = 0.5 * (p1[1] + p2[1])
            sq.append((float(pred) - deep["dnamtl"]) ** 2)
        deep_errs[name_m] = float(np.mean(sq))

    return {
        "probes_present": gse268["probes_present"],
        "coverage_scale": cov,
        "effective_beta_div": float(eff_beta),
        "scores": scores,
        "gains": gains,
        "by_trajectory": per_traj,
        "gate_assignments": {
            "total": 6,
            "true_rank": rank,
            "all_mses": sorted(val for _, val in gate_mse),
        },
        "deep_senescence_pdl_104": {
            "mse": deep_errs,
            "gain_vs_repeat_average": float(
                pct_gain(deep_errs["repeat_average"], deep_errs["gated_division"])
            ),
        },
    }


def evaluate_gse227160(gse227, beta_div, sips_doublings=0.0, donor_weights=None):
    donors = gse227["donors"]
    dw = (
        np.ones(len(donors), float)
        if donor_weights is None
        else np.asarray(donor_weights, float)
    )
    dw = dw / np.sum(dw)
    cond_order = ("Middle_passaged", "RS", "IRR_SIPS", "Dox_SIPS")
    models = ("gated_division", "repeat_young", "generic_senescence", "uniform_shift")

    donor_mses = {k: [] for k in models}
    donor_maes = {k: [] for k in models}
    state_mean_changes = {c: [] for c in cond_order}
    state_pred_changes = {c: [] for c in cond_order}

    for d in donors:
        y0 = d["states"]["Young"]
        rs_d = d["rs_doublings"]
        obs = np.array([d["states"][c] for c in cond_order], float)
        for idx, c in enumerate(cond_order):
            state_mean_changes[c].append(float(obs[idx] - y0))

        div_steps = np.array([0.5 * rs_d, rs_d, sips_doublings, sips_doublings], float)
        sen_steps = np.array([0.5 * rs_d, rs_d, rs_d, rs_d], float)
        uni_steps = np.full(4, float(np.mean([0.5 * rs_d, rs_d, 0.0, 0.0])))
        for idx, c in enumerate(cond_order):
            state_pred_changes[c].append(float(beta_div * div_steps[idx]))

        preds = {
            "gated_division": y0 + beta_div * div_steps,
            "repeat_young": np.full(4, y0),
            "generic_senescence": y0 + beta_div * sen_steps,
            "uniform_shift": y0 + beta_div * uni_steps,
        }
        for name, pred in preds.items():
            diff = pred - obs
            donor_mses[name].append(float(np.mean(diff**2)))
            donor_maes[name].append(float(np.mean(np.abs(diff))))

    scores = {
        k: {
            "donor_mse": float(np.sum(dw * np.asarray(donor_mses[k]))),
            "donor_rmse": float(math.sqrt(np.sum(dw * np.asarray(donor_mses[k])))),
            "donor_mae": float(np.sum(dw * np.asarray(donor_maes[k]))),
        }
        for k in models
    }
    g_mse = scores["gated_division"]["donor_mse"]
    gains = {
        k: float(pct_gain(scores[k]["donor_mse"], g_mse))
        for k in models
        if k != "gated_division"
    }
    donors_improved_vs_young = sum(
        1
        for i in range(len(donors))
        if donor_mses["gated_division"][i] < donor_mses["repeat_young"][i]
    )
    donors_improved_vs_sen = sum(
        1
        for i in range(len(donors))
        if donor_mses["gated_division"][i] < donor_mses["generic_senescence"][i]
    )
    return {
        "n_donors": len(donors),
        "probes_present": gse227["probes_present"],
        "sips_doublings": float(sips_doublings),
        "scores": scores,
        "gains": gains,
        "donors_improved_vs_repeat_young": donors_improved_vs_young,
        "donors_improved_vs_generic_senescence": donors_improved_vs_sen,
        "mean_observed_change_kb": {
            c: float(np.mean(v)) for c, v in state_mean_changes.items()
        },
        "mean_predicted_change_kb": {
            c: float(np.mean(v)) for c, v in state_pred_changes.items()
        },
    }


def build(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("PLAN.md digest mismatch")
    sturm, gse268, gse227 = read(folder, download)
    lines = sorted({t["line"] for t in sturm})
    tert_neg_lines = [ln for ln in lines if ln != "HEK293"]

    # Test 1: Sturm prospective donor-holdout across DNAmTL, PCDNAmTL, and log(T/S)
    sturm_dnamtl = evaluate_sturm(sturm, "dnamtl")
    sturm_pcdnamtl = evaluate_sturm(sturm, "pcdnamtl")
    sturm_ts = evaluate_sturm(sturm, "log_ts")

    # Single-line omissions in Sturm (holding out 1 line from the entire 10-line evaluation)
    sturm_omissions = {
        k: []
        for k in (
            "repeat_average",
            "calendar_drift",
            "passage_drift",
            "ungated_division",
            "statistical_ridge",
        )
    }
    for drop in lines:
        sub_w = {ln: (0.0 if ln == drop else 1.0) for ln in lines}
        sub_res = evaluate_sturm(sturm, "dnamtl", sub_w)
        for k, vals in sturm_omissions.items():
            vals.append(sub_res["gains"][k])

    # 5,000 whole-line bootstrap draws for Sturm (seed 6301)
    rng1 = np.random.default_rng(6301)
    boot1 = {
        k: []
        for k in (
            "repeat_average",
            "calendar_drift",
            "passage_drift",
            "statistical_ridge",
        )
    }
    ignored1 = 0
    for _ in range(5000):
        counts = np.bincount(
            rng1.integers(len(lines), size=len(lines)), minlength=len(lines)
        )
        if np.count_nonzero(counts) < 3:
            ignored1 += 1
            continue
        # Ensure at least one TERT- line in training for every held-out line
        if (
            np.count_nonzero(counts[[i for i, l in enumerate(lines) if l != "HEK293"]])
            < 2
        ):
            ignored1 += 1
            continue
        bw = {ln: float(counts[i]) for i, ln in enumerate(lines)}
        bres = evaluate_sturm(sturm, "dnamtl", bw)
        for k, vals in boot1.items():
            vals.append(bres["gains"][k])

    sturm_dnamtl["single_line_omission_min"] = {
        k: float(min(v)) for k, v in sturm_omissions.items()
    }
    sturm_dnamtl["bootstrap"] = {
        "draws": 5000,
        "valid": 5000 - ignored1,
        "intervals": {
            k: [float(v) for v in np.percentile(vals, [2.5, 97.5])]
            for k, vals in boot1.items()
        },
    }

    # Frozen full-Sturm biophysical rates for external zero-shot transfer
    full_rates = learn_sturm_rates(sturm, "dnamtl")

    # Test 2: Zero-shot cross-lab transfer to GSE268145
    tr_268 = evaluate_gse268145(
        gse268, full_rates["beta_div"], full_rates["beta_all_div"]
    )
    tr_268_unscaled = evaluate_gse268145(
        gse268, full_rates["beta_div"], full_rates["beta_all_div"], scale=1.0
    )
    omit_268 = {
        k: []
        for k in (
            "repeat_last",
            "repeat_average",
            "ungated_division",
            "unconditional_drift",
        )
    }
    for drop in tert_neg_lines:
        sub_rates = learn_sturm_rates(
            sturm, "dnamtl", {ln: (0.0 if ln == drop else 1.0) for ln in lines}
        )
        sub_268 = evaluate_gse268145(
            gse268, sub_rates["beta_div"], sub_rates["beta_all_div"]
        )
        for k, vals in omit_268.items():
            vals.append(sub_268["gains"][k])

    rng2 = np.random.default_rng(6302)
    boot2 = {
        k: []
        for k in (
            "repeat_last",
            "repeat_average",
            "ungated_division",
            "unconditional_drift",
        )
    }
    future_lens = [len(t["points"]) - 2 for t in gse268["trajectories"]]
    for _ in range(5000):
        c_st = np.bincount(
            rng2.integers(len(lines), size=len(lines)), minlength=len(lines)
        )
        if (
            np.count_nonzero(c_st[[i for i, l in enumerate(lines) if l != "HEK293"]])
            < 1
        ):
            continue
        b_rates = learn_sturm_rates(
            sturm, "dnamtl", {ln: float(c_st[i]) for i, ln in enumerate(lines)}
        )
        sw = [
            np.bincount(rng2.integers(m_len, size=m_len), minlength=m_len).astype(float)
            for m_len in future_lens
        ]
        b268 = evaluate_gse268145(
            gse268, b_rates["beta_div"], b_rates["beta_all_div"], stage_weights=sw
        )
        for k, vals in boot2.items():
            vals.append(b268["gains"][k])

    tr_268["unscaled_sensitivity_gains"] = tr_268_unscaled["gains"]
    tr_268["sturm_donor_omission_min"] = {k: float(min(v)) for k, v in omit_268.items()}
    tr_268["bootstrap_intervals"] = {
        k: [float(v) for v in np.percentile(vals, [2.5, 97.5])]
        for k, vals in boot2.items()
    }

    # Test 3: Zero-shot multi-donor, multi-tissue specificity in GSE227160
    tr_227 = evaluate_gse227160(gse227, full_rates["beta_div"], sips_doublings=0.0)
    tr_227_sips2 = evaluate_gse227160(
        gse227, full_rates["beta_div"], sips_doublings=2.0
    )

    # Within-donor condition permutation test (5,000 draws, seed 6303)
    rng3 = np.random.default_rng(6303)
    cond_order = ("Middle_passaged", "RS", "IRR_SIPS", "Dox_SIPS")
    obs_mse_227 = tr_227["scores"]["gated_division"]["donor_mse"]
    perm_mses = []
    for _ in range(5000):
        d_ms = []
        for d in gse227["donors"]:
            y0 = d["states"]["Young"]
            rs_d = d["rs_doublings"]
            steps = rng3.permutation(np.array([0.5 * rs_d, rs_d, 0.0, 0.0]))
            obs = np.array([d["states"][c] for c in cond_order], float)
            pred = y0 + full_rates["beta_div"] * steps
            d_ms.append(float(np.mean((pred - obs) ** 2)))
        perm_mses.append(float(np.mean(d_ms)))
    perm_tail_227 = float(
        (1 + sum(1 for v in perm_mses if v <= obs_mse_227 + 1e-12)) / 5001
    )

    # Paired Sturm + GSE227160 donor bootstrap (5,000 draws, seed 6304) and omissions
    rng4 = np.random.default_rng(6304)
    boot3 = {"repeat_young": [], "generic_senescence": [], "uniform_shift": []}
    n_d227 = len(gse227["donors"])
    for _ in range(5000):
        c_st = np.bincount(
            rng4.integers(len(lines), size=len(lines)), minlength=len(lines)
        )
        if (
            np.count_nonzero(c_st[[i for i, l in enumerate(lines) if l != "HEK293"]])
            < 1
        ):
            continue
        b_rates = learn_sturm_rates(
            sturm, "dnamtl", {ln: float(c_st[i]) for i, ln in enumerate(lines)}
        )
        dw = np.bincount(rng4.integers(n_d227, size=n_d227), minlength=n_d227).astype(
            float
        )
        b227 = evaluate_gse227160(gse227, b_rates["beta_div"], donor_weights=dw)
        for k, vals in boot3.items():
            vals.append(b227["gains"][k])

    omit_227_test = []
    for j in range(n_d227):
        dw = np.ones(n_d227, float)
        dw[j] = 0.0
        sub = evaluate_gse227160(gse227, full_rates["beta_div"], donor_weights=dw)
        omit_227_test.append(
            min(sub["gains"]["repeat_young"], sub["gains"]["generic_senescence"])
        )
    omit_227_train = []
    for drop in tert_neg_lines:
        sr = learn_sturm_rates(
            sturm, "dnamtl", {ln: (0.0 if ln == drop else 1.0) for ln in lines}
        )
        sub = evaluate_gse227160(gse227, sr["beta_div"])
        omit_227_train.append(
            min(sub["gains"]["repeat_young"], sub["gains"]["generic_senescence"])
        )

    tr_227["sips_two_doublings_gains"] = tr_227_sips2["gains"]
    tr_227["permutation_tail"] = perm_tail_227
    tr_227["bootstrap_intervals"] = {
        k: [float(v) for v in np.percentile(vals, [2.5, 97.5])]
        for k, vals in boot3.items()
    }
    tr_227["min_test_donor_omission_gain"] = float(min(omit_227_test))
    tr_227["min_train_donor_omission_gain"] = float(min(omit_227_train))

    # Strict three-study pass gate from PLAN.md
    s1 = sturm_dnamtl["scores"]
    g1_mse = s1["gated_division"]["traj_mse"]
    g1_mae = s1["gated_division"]["traj_mae"]
    req1 = (
        "repeat_last",
        "repeat_average",
        "calendar_drift",
        "passage_drift",
        "ungated_division",
        "statistical_ridge",
    )
    pass1 = bool(
        all(g1_mse < s1[k]["traj_mse"] and g1_mae < s1[k]["traj_mae"] for k in req1)
        and all(
            sturm_dnamtl["bootstrap"]["intervals"][k][0] > 0
            for k in ("repeat_average", "calendar_drift", "statistical_ridge")
        )
        and all(v > 0 for v in sturm_dnamtl["single_line_omission_min"].values())
    )

    req2 = ("repeat_last", "repeat_average", "ungated_division", "unconditional_drift")
    pass2 = bool(
        all(tr_268["gains"][k] >= 25.0 for k in req2)
        and tr_268["gate_assignments"]["true_rank"] == 1
        and all(v > 0 for v in tr_268["sturm_donor_omission_min"].values())
        and all(tr_268["bootstrap_intervals"][k][0] > 0 for k in req2)
    )

    s3 = tr_227["scores"]
    req3 = ("repeat_young", "generic_senescence", "uniform_shift")
    pass3 = bool(
        all(
            s3["gated_division"]["donor_mse"] < s3[k]["donor_mse"]
            and s3["gated_division"]["donor_mae"] < s3[k]["donor_mae"]
            for k in req3
        )
        and tr_227["donors_improved_vs_repeat_young"] == 6
        and tr_227["donors_improved_vs_generic_senescence"] == 6
        and tr_227["permutation_tail"] < 0.01
        and tr_227["bootstrap_intervals"]["repeat_young"][0] > 0
        and tr_227["bootstrap_intervals"]["generic_senescence"][0] > 0
    )

    return {
        "plan": PLAN,
        "frozen_sturm_rates": full_rates,
        "sturm": {
            "dnamtl": sturm_dnamtl,
            "pcdnamtl": sturm_pcdnamtl,
            "log_ts": sturm_ts,
            "passes": pass1,
        },
        "gse268145": {**tr_268, "passes": pass2},
        "gse227160": {**tr_227, "passes": pass3},
        "passes": bool(pass1 and pass2 and pass3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    out = build(args.folder, args.download)
    text = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if args.write:
        (HERE / "results.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
