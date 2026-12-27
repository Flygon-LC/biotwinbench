"""Hayflick division deceleration, prospective controls, and 3-lab DNAmTL audit."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_gate as m

from .evaluate import HERE, learn_sturm_rates, outcome_value, pct_gain, ridge_rows
from .sources import read

PLAN = "1410b2df50709557bf51f5d3bb8d0544b548b8945504de05ce9286fda83f57ad"
PROSPECTIVE_MODELS = (
    "hayflick_gated",
    "hayflick_ungated",
    "linear_gated",
    "calendar_drift",
    "prospective_ridge",
    "repeat_last",
    "repeat_average",
)
STEP_MODELS = (
    "known_division_gated",
    "known_division_ungated",
    "passage_drift",
    "statistical_ridge",
    "repeat_last",
    "repeat_average",
)


def training_ceiling(trajectories, line_weights):
    pdls = []
    for tr in trajectories:
        if tr["tert"] != 0:
            continue
        cnt = round(float(line_weights.get(tr["line"], 0.0)))
        if cnt <= 0:
            continue
        vals = [p[2] for p in tr["points"]]
        pdls.extend(vals * cnt)
    if not pdls:
        raise ValueError("No training TERT- observations")
    return float(np.percentile(pdls, 95.0))


def prospective_ridge_rows(trajectories, assay, mean_age):
    x_list, y_list, donors, tw = [], [], [], []
    for tr in trajectories:
        pts = tr["points"]
        p1, p2 = pts[0], pts[1]
        l1, l2 = outcome_value(p1, assay), outcome_value(p2, assay)
        _, r_hat = m.project_divisions(
            p1[0], p2[0], p1[2], p2[2], [p2[0]], arrested=tr["arrested"]
        )
        age = mean_age if tr["age"] is None else tr["age"]
        future = pts[2:]
        w = 1.0 / len(future)
        for pk in future:
            lk = outcome_value(pk, assay)
            x_list.append([l2, l2 - l1, p2[2], r_hat, pk[0] - p2[0], age, tr["female"]])
            y_list.append(lk - l2)
            donors.append(tr["line"])
            tw.append(w)
    return (
        np.asarray(x_list, float),
        np.asarray(y_list, float),
        donors,
        np.asarray(tw, float),
    )


def score_assay(trajectories, assay, line_weights=None, mode="both", cached_rows=None):
    lines = sorted({t["line"] for t in trajectories})
    lw = {ln: 1.0 for ln in lines} if line_weights is None else line_weights

    if mode == "prospective":
        uniq_keys = PROSPECTIVE_MODELS
    elif mode == "step":
        uniq_keys = STEP_MODELS
    else:
        uniq_keys = tuple(dict.fromkeys((*PROSPECTIVE_MODELS, *STEP_MODELS)))
    traj_mse = {k: [] for k in uniq_keys}
    traj_mae = {k: [] for k in uniq_keys}
    meta = []
    ceilings = []

    for held in lines:
        if lw.get(held, 0.0) <= 0:
            continue
        train_w = {ln: (0.0 if ln == held else lw.get(ln, 0.0)) for ln in lines}
        rates = learn_sturm_rates(trajectories, assay, train_w)
        d_max = training_ceiling(trajectories, train_w)
        ceilings.append(d_max)

        held_trajs = [t for t in trajectories if t["line"] == held]
        if cached_rows is None:
            train_trajs = [t for t in trajectories if train_w[t["line"]] > 0]
        if mode in ("both", "prospective"):
            if cached_rows is not None:
                xp_all, yp_all, dp_all, twp_all, mask_age = cached_rows["p"]
                tr_m = np.array([train_w[d] > 0 for d in dp_all])
                xp = xp_all[tr_m].copy()
                xp[mask_age[tr_m], 5] = rates["mean_age"]
                yp = yp_all[tr_m]
                dp = [dp_all[i] for i in np.flatnonzero(tr_m)]
                twp = twp_all[tr_m]
            else:
                xp, yp, dp, twp = prospective_ridge_rows(
                    train_trajs, assay, rates["mean_age"]
                )
            pen_p, rw_p = m.tune_donor_ridge(xp, yp, dp, twp, train_w)

        if mode in ("both", "step"):
            if cached_rows is not None:
                xs_all, ys_all, ds_all, tws_all, mask_age = cached_rows["s"]
                tr_m = np.array([train_w[d] > 0 for d in ds_all])
                xs = xs_all[tr_m].copy()
                xs[mask_age[tr_m], 4] = rates["mean_age"]
                ys = ys_all[tr_m]
                ds = [ds_all[i] for i in np.flatnonzero(tr_m)]
                tws = tws_all[tr_m]
            else:
                xs, ys, ds, tws = ridge_rows(train_trajs, assay, rates["mean_age"])
            pen_s, rw_s = m.tune_donor_ridge(xs, ys, ds, tws, train_w)

        for tr in held_trajs:
            pts = tr["points"]
            p1, p2 = pts[0], pts[1]
            l1, l2 = outcome_value(p1, assay), outcome_value(p2, assay)
            future = pts[2:]
            ft = np.array([p[0] for p in future], float)
            fp = np.array([p[1] for p in future], float)
            fd_actual = np.maximum(0.0, np.array([p[2] - p2[2] for p in future], float))
            yk = np.array([outcome_value(p, assay) for p in future], float)

            d12 = max(0.0, p2[2] - p1[2])
            t12 = p2[0] - p1[0]
            p12 = p2[1] - p1[1]
            age = rates["mean_age"] if tr["age"] is None else tr["age"]

            preds = {
                "repeat_last": np.full(len(future), l2),
                "repeat_average": np.full(len(future), 0.5 * (l1 + l2)),
            }
            if mode in ("both", "prospective"):
                fd_lin, r_hat = m.project_divisions(
                    p1[0], p2[0], p1[2], p2[2], ft, arrested=tr["arrested"]
                )
                fd_hay, _ = m.project_hayflick(
                    p1[0],
                    p2[0],
                    p1[2],
                    p2[2],
                    ft,
                    d_max=d_max,
                    tert_gate=tr["tert"],
                    arrested=tr["arrested"],
                )
                fd_hay_ungated, _ = m.project_hayflick(
                    p1[0],
                    p2[0],
                    p1[2],
                    p2[2],
                    ft,
                    d_max=d_max,
                    tert_gate=0,
                    arrested=tr["arrested"],
                )
                xep = np.column_stack(
                    [
                        np.full(len(future), l2),
                        np.full(len(future), l2 - l1),
                        np.full(len(future), p2[2]),
                        np.full(len(future), r_hat),
                        ft - p2[0],
                        np.full(len(future), age),
                        np.full(len(future), tr["female"]),
                    ]
                )
                preds.update(
                    hayflick_gated=m.forecast_trajectory(
                        l1, l2, d12, fd_hay, rates["beta_div"], tr["tert"], True
                    ),
                    hayflick_ungated=m.forecast_trajectory(
                        l1, l2, d12, fd_hay_ungated, rates["beta_div"], 0, True
                    ),
                    linear_gated=m.forecast_trajectory(
                        l1, l2, d12, fd_lin, rates["beta_div"], tr["tert"], True
                    ),
                    calendar_drift=m.forecast_trajectory(
                        l1, l2, t12, ft - p2[0], rates["beta_cal"], 0, True
                    ),
                    prospective_ridge=l2
                    + m.ridge_fit_predict(xp, yp, xep, pen_p, rw_p),
                )
            if mode in ("both", "step"):
                xes = np.column_stack(
                    [
                        np.full(len(future), l2),
                        np.full(len(future), l2 - l1),
                        ft - p2[0],
                        fp - p2[1],
                        np.full(len(future), age),
                        np.full(len(future), tr["female"]),
                    ]
                )
                preds.update(
                    known_division_gated=m.forecast_trajectory(
                        l1, l2, d12, fd_actual, rates["beta_div"], tr["tert"], True
                    ),
                    known_division_ungated=m.forecast_trajectory(
                        l1, l2, d12, fd_actual, rates["beta_div"], 0, True
                    ),
                    passage_drift=m.forecast_trajectory(
                        l1, l2, p12, fp - p2[1], rates["beta_pas"], 0, True
                    ),
                    statistical_ridge=l2
                    + m.ridge_fit_predict(xs, ys, xes, pen_s, rw_s),
                )

            meta.append((tr["line"], float(lw[held])))
            for name in uniq_keys:
                diff = preds[name] - yk
                traj_mse[name].append(float(np.mean(diff**2)))
                traj_mae[name].append(float(np.mean(np.abs(diff))))

    w_tr = np.array([mt[1] for mt in meta], float)
    scores = {}
    for name in uniq_keys:
        ms = np.array(traj_mse[name], float)
        ma = np.array(traj_mae[name], float)
        t_mse = float(np.average(ms, weights=w_tr))
        t_mae = float(np.average(ma, weights=w_tr))
        l_mses, l_ws = [], []
        for ln in lines:
            w = lw.get(ln, 0.0)
            if w <= 0:
                continue
            idx = [i for i, mt in enumerate(meta) if mt[0] == ln]
            l_mses.append(float(np.mean(ms[idx])))
            l_ws.append(w)
        scores[name] = {
            "traj_mse": t_mse,
            "traj_rmse": float(math.sqrt(t_mse)),
            "traj_mae": t_mae,
            "line_mse": float(np.average(l_mses, weights=l_ws)),
        }

    out = {
        "ceiling_pdl_range": [float(min(ceilings)), float(max(ceilings))],
        "scores": scores,
    }
    if mode in ("both", "prospective"):
        p_ref = scores["hayflick_gated"]["traj_mse"]
        p_lref = scores["hayflick_gated"]["line_mse"]
        out["prospective_traj_gains"] = {
            k: float(pct_gain(scores[k]["traj_mse"], p_ref))
            for k in PROSPECTIVE_MODELS
            if k != "hayflick_gated"
        }
        out["prospective_line_gains"] = {
            k: float(pct_gain(scores[k]["line_mse"], p_lref))
            for k in PROSPECTIVE_MODELS
            if k != "hayflick_gated"
        }
    if mode in ("both", "step"):
        s_ref = scores["known_division_gated"]["traj_mse"]
        s_lref = scores["known_division_gated"]["line_mse"]
        out["step_traj_gains"] = {
            k: float(pct_gain(scores[k]["traj_mse"], s_ref))
            for k in STEP_MODELS
            if k != "known_division_gated"
        }
        out["step_line_gains"] = {
            k: float(pct_gain(scores[k]["line_mse"], s_lref))
            for k in STEP_MODELS
            if k != "known_division_gated"
        }
    return out


def directionality_audit(sturm, gse268, gse227):
    # Sturm 57 dividing TERT- trajectories: per-trajectory OLS slope on PDL
    div_trajs = [t for t in sturm if t["tert"] == 0 and not t["arrested"]]
    sturm_slopes = {}
    for assay in ("dnamtl", "pcdnamtl", "log_ts"):
        slopes = []
        for tr in div_trajs:
            pts = np.array(tr["points"], float)
            x = pts[:, 2]
            y = np.array([outcome_value(p, assay) for p in tr["points"]], float)
            if np.std(x) > 1e-9:
                slopes.append(float(np.polyfit(x, y, 1)[0]))
        arr = np.asarray(slopes)
        sturm_slopes[assay] = {
            "n_trajectories": len(arr),
            "negative_slopes": int(np.sum(arr < 0)),
            "positive_slopes": int(np.sum(arr > 0)),
            "median_slope_per_pdl": float(np.median(arr)),
            "mean_slope_per_pdl": float(np.mean(arr)),
        }

    g268_slopes = {}
    for tr in gse268["trajectories"]:
        pts = np.array(tr["points"], float)
        slope = float(np.polyfit(pts[:, 0], pts[:, 1], 1)[0])
        g268_slopes[tr["id"]] = {
            "n_stages": len(pts),
            "pdl_span": [float(pts[0, 0]), float(pts[-1, 0])],
            "slope_kb_per_pdl": slope,
            "total_change_kb": float(pts[-1, 1] - pts[0, 1]),
        }

    rs_less_negative_than_mid = 0
    sips_more_negative_than_rs = 0
    for d in gse227["donors"]:
        s = d["states"]
        d_mid = s["Middle_passaged"] - s["Young"]
        d_rs = s["RS"] - s["Young"]
        d_sips = 0.5 * (s["IRR_SIPS"] + s["Dox_SIPS"]) - s["Young"]
        if d_rs > d_mid:
            rs_less_negative_than_mid += 1
        if d_sips < d_rs:
            sips_more_negative_than_rs += 1

    return {
        "sturm_dividing_tert_negative": sturm_slopes,
        "gse268145_trajectories": g268_slopes,
        "gse227160_donors": {
            "n_donors": len(gse227["donors"]),
            "rs_above_middle_passaged_count": rs_less_negative_than_mid,
            "acute_sips_below_rs_count": sips_more_negative_than_rs,
        },
    }


def build(folder, download=False):
    if sha256((HERE / "DECELERATION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("DECELERATION.md digest mismatch")
    sturm, gse268, gse227 = read(folder, download)
    lines = sorted({t["line"] for t in sturm})

    assays = {}
    cached_by_assay = {}
    mask_age = np.array(
        [tr["age"] is None for tr in sturm for _ in tr["points"][2:]], bool
    )
    for assay in ("log_ts", "pcdnamtl", "dnamtl"):
        cached_by_assay[assay] = {
            "p": (*prospective_ridge_rows(sturm, assay, 0.0), mask_age),
            "s": (*ridge_rows(sturm, assay, 0.0), mask_age),
        }
        base = score_assay(sturm, assay, cached_rows=cached_by_assay[assay])
        # Single-line omissions
        p_omit = {k: [] for k in PROSPECTIVE_MODELS if k != "hayflick_gated"}
        pl_omit = {k: [] for k in PROSPECTIVE_MODELS if k != "hayflick_gated"}
        s_omit = {k: [] for k in STEP_MODELS if k != "known_division_gated"}
        for drop in lines:
            sub = score_assay(
                sturm,
                assay,
                {ln: (0.0 if ln == drop else 1.0) for ln in lines},
                cached_rows=cached_by_assay[assay],
            )
            for k, vals in p_omit.items():
                vals.append(sub["prospective_traj_gains"][k])
                pl_omit[k].append(sub["prospective_line_gains"][k])
            for k, vals in s_omit.items():
                vals.append(sub["step_traj_gains"][k])

        base["omission_min"] = {
            "prospective_traj": {k: float(min(v)) for k, v in p_omit.items()},
            "prospective_line": {k: float(min(v)) for k, v in pl_omit.items()},
            "step_traj": {k: float(min(v)) for k, v in s_omit.items()},
        }
        assays[assay] = base

    for seed, mode in [(6305, "prospective"), (6306, "step")]:
        rng = np.random.default_rng(seed)
        draws_w = []
        for _ in range(5000):
            c = np.bincount(
                rng.integers(len(lines), size=len(lines)), minlength=len(lines)
            )
            if np.count_nonzero(c) < 3:
                continue
            if (
                np.count_nonzero(c[[i for i, l in enumerate(lines) if l != "HEK293"]])
                < 2
            ):
                continue
            draws_w.append({ln: float(c[i]) for i, ln in enumerate(lines)})

        for assay in ("log_ts", "pcdnamtl", "dnamtl"):
            keys = (
                [k for k in PROSPECTIVE_MODELS if k != "hayflick_gated"]
                if mode == "prospective"
                else [k for k in STEP_MODELS if k != "known_division_gated"]
            )
            t_boot = {k: [] for k in keys}
            l_boot = {k: [] for k in keys}
            t_field = (
                "prospective_traj_gains" if mode == "prospective" else "step_traj_gains"
            )
            l_field = (
                "prospective_line_gains" if mode == "prospective" else "step_line_gains"
            )
            for bw in draws_w:
                res = score_assay(
                    sturm, assay, bw, mode=mode, cached_rows=cached_by_assay[assay]
                )
                for k in keys:
                    t_boot[k].append(res[t_field][k])
                    l_boot[k].append(res[l_field][k])
            assays[assay][f"{mode}_bootstrap"] = {
                "draws": 5000,
                "valid": len(draws_w),
                "traj_intervals": {
                    k: [float(v) for v in np.percentile(vals, [2.5, 97.5])]
                    for k, vals in t_boot.items()
                },
                "line_intervals": {
                    k: [float(v) for v in np.percentile(vals, [2.5, 97.5])]
                    for k, vals in l_boot.items()
                },
            }

    return {
        "plan": PLAN,
        "assays": assays,
        "directionality_audit": directionality_audit(sturm, gse268, gse227),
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
        (HERE / "deceleration.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
