"""Execute the locked three-country Hayflick physical telomere evaluation."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_hayflick as m

from .sources import read

HERE = Path(__file__).resolve().parent
PLAN = "e1ad248ca9282050460a0dbce0218e91ae5f5ef7874fec475bc3f47d5190efcd"

USA_MODELS = (
    "hayflick_gated",
    "hayflick_ungated",
    "linear_gated",
    "calendar_drift",
    "prospective_ridge",
    "repeat_last",
    "repeat_average",
    "own_trend",
)
KOREA_ZERO_SHOT_MODELS = (
    "hayflick_gated",
    "sturm_linear_division",
    "sturm_calendar_drift",
    "repeat_last",
    "repeat_average",
    "own_trend",
    "single_anchor_hayflick",
)


def pct_gain(ref_mse, model_mse):
    if ref_mse <= 0:
        raise ValueError("Zero reference error")
    return 100.0 * (1.0 - model_mse / ref_mse)


def sturm_ridge_table(trajectories):
    x_rows, y_rows, lines, tw, age_missing = [], [], [], [], []
    for tr in trajectories:
        p1, p2 = tr["points"][0], tr["points"][1]
        y1, y2 = math.log(p1[3]), math.log(p2[3])
        r0 = (
            0.0
            if tr["arrested"]
            else float(np.clip((p2[2] - p1[2]) / (p2[0] - p1[0]), 0.0, 2.0))
        )
        fut = tr["points"][2:]
        w = 1.0 / len(fut)
        for pk in fut:
            x_rows.append(
                [
                    y2,
                    y2 - y1,
                    p2[2],
                    r0,
                    pk[0] - p2[0],
                    0.0 if tr["age"] is None else tr["age"],
                    tr["female"],
                ]
            )
            y_rows.append(math.log(pk[3]) - y2)
            lines.append(tr["line"])
            tw.append(w)
            age_missing.append(tr["age"] is None)
    return (
        np.asarray(x_rows, float),
        np.asarray(y_rows, float),
        lines,
        np.asarray(tw, float),
        np.asarray(age_missing, bool),
    )


def score_usa_sturm(trajectories, line_weights=None, cached_ridge=None):
    lines = sorted({t["line"] for t in trajectories})
    lw = {ln: 1.0 for ln in lines} if line_weights is None else line_weights
    if cached_ridge is None:
        cached_ridge = sturm_ridge_table(trajectories)
    x_all, y_all, g_all, tw_all, miss_age = cached_ridge

    traj_mse = {k: [] for k in (*USA_MODELS, "single_anchor_hayflick")}
    traj_mae = {k: [] for k in (*USA_MODELS, "single_anchor_hayflick")}
    meta = []

    for held in lines:
        if lw.get(held, 0.0) <= 0:
            continue
        train_w = {ln: (0.0 if ln == held else lw.get(ln, 0.0)) for ln in lines}
        params = m.HayflickParams.fit(trajectories, train_w)

        ages, age_w = [], []
        for tr in trajectories:
            w = train_w[tr["line"]]
            if w > 0 and tr["age"] is not None:
                ages.append(tr["age"])
                age_w.append(w)
        mean_age = float(np.average(ages, weights=age_w)) if ages else 0.0

        tr_mask = np.array([train_w[g] > 0 for g in g_all])
        xt = x_all[tr_mask].copy()
        xt[miss_age[tr_mask], 5] = mean_age
        yt = y_all[tr_mask]
        gt = [g_all[i] for i in np.flatnonzero(tr_mask)]
        twt = tw_all[tr_mask]
        pen, rw_t = m.tune_group_ridge(xt, yt, gt, twt, train_w)

        for tr in [t for t in trajectories if t["line"] == held]:
            p1, p2 = tr["points"][0], tr["points"][1]
            y1, y2 = math.log(p1[3]), math.log(p2[3])
            fut = tr["points"][2:]
            ft = np.array([p[0] for p in fut], float)
            yk = np.array([math.log(p[3]) for p in fut], float)
            r0 = params.velocity(p1[0], p2[0], p1[2], p2[2], arrested=tr["arrested"])
            age = mean_age if tr["age"] is None else tr["age"]
            xe = np.column_stack(
                [
                    np.full(len(fut), y2),
                    np.full(len(fut), y2 - y1),
                    np.full(len(fut), p2[2]),
                    np.full(len(fut), r0),
                    ft - p2[0],
                    np.full(len(fut), age),
                    np.full(len(fut), tr["female"]),
                ]
            )
            preds = {
                "hayflick_gated": params.forecast_from_prefix(
                    p1[0],
                    p2[0],
                    p1[2],
                    p2[2],
                    p1[3],
                    p2[3],
                    ft,
                    tr["tert"],
                    tr["arrested"],
                    True,
                    True,
                ),
                "hayflick_ungated": params.forecast_from_prefix(
                    p1[0],
                    p2[0],
                    p1[2],
                    p2[2],
                    p1[3],
                    p2[3],
                    ft,
                    0,
                    tr["arrested"],
                    True,
                    True,
                ),
                "linear_gated": params.forecast_from_prefix(
                    p1[0],
                    p2[0],
                    p1[2],
                    p2[2],
                    p1[3],
                    p2[3],
                    ft,
                    tr["tert"],
                    tr["arrested"],
                    False,
                    True,
                ),
                "calendar_drift": params.forecast_calendar_drift(
                    p1[0], p2[0], p1[3], p2[3], ft, True
                ),
                "prospective_ridge": y2 + m.ridge_predict(xt, yt, xe, pen, rw_t),
                "repeat_last": np.full(len(fut), y2),
                "repeat_average": np.full(len(fut), 0.5 * (y1 + y2)),
                "own_trend": y2 + ((y2 - y1) / (p2[0] - p1[0])) * (ft - p2[0]),
                "single_anchor_hayflick": params.forecast_from_prefix(
                    p1[0],
                    p2[0],
                    p1[2],
                    p2[2],
                    p1[3],
                    p2[3],
                    ft,
                    tr["tert"],
                    tr["arrested"],
                    True,
                    False,
                ),
            }
            meta.append((tr["line"], float(lw[held]), len(fut)))
            for name, pred in preds.items():
                diff = pred - yk
                traj_mse[name].append(float(np.mean(diff**2)))
                traj_mae[name].append(float(np.mean(np.abs(diff))))

    w_tr = np.array([mt[1] for mt in meta], float)
    scores = {}
    for name, mse_list in traj_mse.items():
        ms = np.asarray(mse_list, float)
        ma = np.asarray(traj_mae[name], float)
        t_mse = float(np.average(ms, weights=w_tr))
        t_mae = float(np.average(ma, weights=w_tr))
        l_ms, l_ws = [], []
        for ln in lines:
            w = lw.get(ln, 0.0)
            if w <= 0:
                continue
            idx = [i for i, mt in enumerate(meta) if mt[0] == ln]
            l_ms.append(float(np.mean(ms[idx])))
            l_ws.append(w)
        scores[name] = {
            "traj_mse": t_mse,
            "traj_rmse": float(math.sqrt(t_mse)),
            "traj_mae": t_mae,
            "line_mse": float(np.average(l_ms, weights=l_ws)),
        }

    ref = scores["hayflick_gated"]["traj_mse"]
    gains = {
        k: float(pct_gain(scores[k]["traj_mse"], ref))
        for k in USA_MODELS
        if k != "hayflick_gated"
    }
    return {
        "n_lines": sum(1 for ln in lines if lw.get(ln, 0.0) > 0),
        "n_trajectories": len(meta),
        "n_forecasts": sum(mt[2] for mt in meta),
        "scores": scores,
        "gains": gains,
    }


def score_korea_prospective(
    donors, params, donor_weights=None, include_local_ridge=True
):
    dw = (
        np.ones(len(donors), float)
        if donor_weights is None
        else np.asarray(donor_weights, float)
    )
    dw = dw / float(np.sum(dw))

    d_mse = {k: [] for k in KOREA_ZERO_SHOT_MODELS}
    d_mae = {k: [] for k in KOREA_ZERO_SHOT_MODELS}

    for d in donors:
        p1, p3 = d["points"][0], d["points"][1]
        y1, y3 = math.log(p1[3]), math.log(p3[3])
        fut = d["points"][2:]
        ft = np.array([p[0] for p in fut], float)
        yk = np.array([math.log(p[3]) for p in fut], float)

        preds = {
            "hayflick_gated": params.forecast_from_prefix(
                p1[0], p3[0], p1[2], p3[2], p1[3], p3[3], ft, 0, False, True, True
            ),
            "sturm_linear_division": params.forecast_from_prefix(
                p1[0], p3[0], p1[2], p3[2], p1[3], p3[3], ft, 0, False, False, True
            ),
            "sturm_calendar_drift": params.forecast_calendar_drift(
                p1[0], p3[0], p1[3], p3[3], ft, True
            ),
            "repeat_last": np.full(len(fut), y3),
            "repeat_average": np.full(len(fut), 0.5 * (y1 + y3)),
            "own_trend": y3 + ((y3 - y1) / (p3[0] - p1[0])) * (ft - p3[0]),
            "single_anchor_hayflick": params.forecast_from_prefix(
                p1[0], p3[0], p1[2], p3[2], p1[3], p3[3], ft, 0, False, True, False
            ),
        }
        for name, pred in preds.items():
            diff = pred - yk
            d_mse[name].append(float(np.mean(diff**2)))
            d_mae[name].append(float(np.mean(np.abs(diff))))

    if include_local_ridge:
        # Leave-one-Korean-donor-out local 7-feature and 8-feature (+ early log TA) ridge
        x7, x8, yr, grp, rw = [], [], [], [], []
        for d in donors:
            p1, p3 = d["points"][0], d["points"][1]
            y1, y3 = math.log(p1[3]), math.log(p3[3])
            ta_mean = 0.5 * (math.log(p1[4]) + math.log(p3[4]))
            r0 = params.velocity(p1[0], p3[0], p1[2], p3[2])
            fut = d["points"][2:]
            w = 1.0 / len(fut)
            for pk in fut:
                base_row = [
                    y3,
                    y3 - y1,
                    p3[2],
                    r0,
                    pk[0] - p3[0],
                    d["age"],
                    d["female"],
                ]
                x7.append(base_row)
                x8.append([*base_row, ta_mean])
                yr.append(math.log(pk[3]) - y3)
                grp.append(d["id"])
                rw.append(w)
        x7_a, x8_a, yr_a, rw_a = (
            np.asarray(x7, float),
            np.asarray(x8, float),
            np.asarray(yr, float),
            np.asarray(rw, float),
        )
        for key, x_mat in [
            ("local_prospective_ridge", x7_a),
            ("local_telomerase_ridge", x8_a),
        ]:
            d_mse[key], d_mae[key] = [], []
            for d in donors:
                tr_m = np.array([g != d["id"] for g in grp])
                va_m = ~tr_m
                gt = [grp[i] for i in np.flatnonzero(tr_m)]
                pen, w_t = m.tune_group_ridge(x_mat[tr_m], yr_a[tr_m], gt, rw_a[tr_m])
                p3_y = math.log(d["points"][1][3])
                yk = np.array([math.log(p[3]) for p in d["points"][2:]], float)
                pred = p3_y + m.ridge_predict(
                    x_mat[tr_m], yr_a[tr_m], x_mat[va_m], pen, w_t
                )
                diff = pred - yk
                d_mse[key].append(float(np.mean(diff**2)))
                d_mae[key].append(float(np.mean(np.abs(diff))))

    scores = {
        name: {
            "donor_mse": float(np.sum(dw * np.asarray(ms))),
            "donor_rmse": float(math.sqrt(np.sum(dw * np.asarray(ms)))),
            "donor_mae": float(np.sum(dw * np.asarray(d_mae[name]))),
        }
        for name, ms in d_mse.items()
    }
    ref = scores["hayflick_gated"]["donor_mse"]
    gains = {
        name: float(pct_gain(sc["donor_mse"], ref))
        for name, sc in scores.items()
        if name != "hayflick_gated"
    }
    improved_vs_avg = sum(
        1
        for i in range(len(donors))
        if d_mse["hayflick_gated"][i] < d_mse["repeat_average"][i]
    )
    improved_vs_cal = sum(
        1
        for i in range(len(donors))
        if d_mse["hayflick_gated"][i] < d_mse["sturm_calendar_drift"][i]
    )
    improved_vs_last = sum(
        1
        for i in range(len(donors))
        if d_mse["hayflick_gated"][i] < d_mse["repeat_last"][i]
    )
    return {
        "n_donors": len(donors),
        "n_forecasts": sum(len(d["points"]) - 2 for d in donors),
        "scores": scores,
        "gains": gains,
        "donors_improved": {
            "vs_repeat_last": improved_vs_last,
            "vs_repeat_average": improved_vs_avg,
            "vs_sturm_calendar_drift": improved_vs_cal,
        },
    }


def score_known_divisions_two_countries(
    korea_donors, czech_lineages, params, kw=None, cw=None
):
    kw_a = np.ones(len(korea_donors), float) if kw is None else np.asarray(kw, float)
    kw_a = kw_a / float(np.sum(kw_a))
    cw_a = np.ones(len(czech_lineages), float) if cw is None else np.asarray(cw, float)
    cw_a = cw_a / float(np.sum(cw_a))

    # Korea known divisions
    k_models = (
        "known_division_gated",
        "sturm_passage_drift",
        "repeat_last",
        "repeat_average",
    )
    k_mse = {k: [] for k in k_models}
    k_mae = {k: [] for k in k_models}
    for d in korea_donors:
        p1, p3 = d["points"][0], d["points"][1]
        y1, y3 = math.log(p1[3]), math.log(p3[3])
        fut = d["points"][2:]
        fd = np.array([p[2] for p in fut], float)
        fp = np.array([p[1] for p in fut], float)
        yk = np.array([math.log(p[3]) for p in fut], float)
        anc_p = 0.5 * ((y1 + params.beta_pas * (p3[1] - p1[1])) + y3)
        preds = {
            "known_division_gated": params.forecast_known_divisions(
                p1[2], p3[2], p1[3], p3[3], fd, 0, True
            ),
            "sturm_passage_drift": anc_p + params.beta_pas * (fp - p3[1]),
            "repeat_last": np.full(len(fut), y3),
            "repeat_average": np.full(len(fut), 0.5 * (y1 + y3)),
        }
        for name, pred in preds.items():
            diff = pred - yk
            k_mse[name].append(float(np.mean(diff**2)))
            k_mae[name].append(float(np.mean(np.abs(diff))))

    k_scores = {
        name: {
            "donor_mse": float(np.sum(kw_a * np.asarray(ms))),
            "donor_mae": float(np.sum(kw_a * np.asarray(k_mae[name]))),
        }
        for name, ms in k_mse.items()
    }
    k_ref = k_scores["known_division_gated"]["donor_mse"]
    k_gains = {
        name: float(pct_gain(sc["donor_mse"], k_ref))
        for name, sc in k_scores.items()
        if name != "known_division_gated"
    }

    # Czech Republic known divisions (p2 -> p7)
    c_models = ("known_division_gated", "sturm_passage_drift", "repeat_p2")
    c_mse = {k: [] for k in c_models}
    c_mae = {k: [] for k in c_models}
    lengthened_count = 0
    for lin in czech_lineages:
        y2 = math.log(lin["ts_p2"])
        y7 = math.log(lin["ts_p7"])
        if y7 > y2:
            lengthened_count += 1
        dpd = max(0.0, lin["pd_p7"] - lin["pd_p2"])
        preds = {
            "known_division_gated": y2 + params.beta_div * dpd,
            "sturm_passage_drift": y2 + params.beta_pas * 5.0,
            "repeat_p2": y2,
        }
        for name, pred in preds.items():
            diff = pred - y7
            c_mse[name].append(float(diff**2))
            c_mae[name].append(float(abs(diff)))

    c_scores = {
        name: {
            "donor_mse": float(np.sum(cw_a * np.asarray(ms))),
            "donor_mae": float(np.sum(cw_a * np.asarray(c_mae[name]))),
        }
        for name, ms in c_mse.items()
    }
    c_ref = c_scores["known_division_gated"]["donor_mse"]
    c_gains = {
        name: float(pct_gain(sc["donor_mse"], c_ref))
        for name, sc in c_scores.items()
        if name != "known_division_gated"
    }
    c_improved = sum(
        1
        for i in range(len(czech_lineages))
        if c_mse["known_division_gated"][i] < c_mse["repeat_p2"][i]
    )

    return {
        "korea": {
            "n_donors": len(korea_donors),
            "scores": k_scores,
            "gains": k_gains,
        },
        "czech": {
            "n_donors": len(czech_lineages),
            "apparent_lengthening_donors": lengthened_count,
            "donors_improved_vs_repeat_p2": c_improved,
            "scores": c_scores,
            "gains": c_gains,
        },
    }


def usa_passes(usa):
    """Every required comparison must improve strictly, including the TERT ablation."""
    u_sc = usa["scores"]
    u_req = (
        "repeat_last",
        "repeat_average",
        "own_trend",
        "calendar_drift",
        "linear_gated",
        "hayflick_ungated",
        "prospective_ridge",
    )
    return bool(
        all(
            u_sc["hayflick_gated"]["traj_mse"] < u_sc[k]["traj_mse"]
            and u_sc["hayflick_gated"]["traj_mae"] < u_sc[k]["traj_mae"]
            for k in u_req
        )
        and all(usa["single_line_omission_min"][k] > 0.0 for k in u_req)
        and all(
            usa["bootstrap"]["intervals"][k][0] > 0.0
            for k in ("repeat_last", "repeat_average", "calendar_drift", "linear_gated")
        )
    )


def build(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("PLAN.md digest mismatch")
    sturm, korea, czech = read(folder, download)
    lines = sorted({t["line"] for t in sturm})
    tert_neg_lines = [ln for ln in lines if ln != "HEK293"]

    # 1. USA Sturm donor-holdout evaluation
    cached_ridge = sturm_ridge_table(sturm)
    usa = score_usa_sturm(sturm, cached_ridge=cached_ridge)
    usa_omit = {k: [] for k in USA_MODELS if k != "hayflick_gated"}
    for drop in lines:
        sub = score_usa_sturm(
            sturm,
            {ln: (0.0 if ln == drop else 1.0) for ln in lines},
            cached_ridge=cached_ridge,
        )
        for k, vals in usa_omit.items():
            vals.append(sub["gains"][k])

    rng1 = np.random.default_rng(6401)
    usa_boot = {
        k: []
        for k in (
            "repeat_last",
            "repeat_average",
            "calendar_drift",
            "linear_gated",
            "prospective_ridge",
        )
    }
    valid1 = 0
    for _ in range(5000):
        c = np.bincount(
            rng1.integers(len(lines), size=len(lines)), minlength=len(lines)
        )
        if np.count_nonzero(c) < 3:
            continue
        if np.count_nonzero(c[[i for i, l in enumerate(lines) if l != "HEK293"]]) < 2:
            continue
        valid1 += 1
        sub = score_usa_sturm(
            sturm,
            {ln: float(c[i]) for i, ln in enumerate(lines)},
            cached_ridge=cached_ridge,
        )
        for k, vals in usa_boot.items():
            vals.append(sub["gains"][k])

    usa["single_line_omission_min"] = {k: float(min(v)) for k, v in usa_omit.items()}
    usa["bootstrap"] = {
        "draws": 5000,
        "valid": valid1,
        "intervals": {
            k: [float(v) for v in np.percentile(vals, [2.5, 97.5])]
            for k, vals in usa_boot.items()
        },
    }

    # Freeze full Sturm parameters
    frozen = m.HayflickParams.fit(sturm)

    # 2. South Korea zero-shot calendar-prospective evaluation
    kor = score_korea_prospective(korea, frozen, include_local_ridge=True)
    kor_keys = (
        "repeat_last",
        "repeat_average",
        "own_trend",
        "sturm_calendar_drift",
        "sturm_linear_division",
    )
    kor_train_omit = {k: [] for k in kor_keys}
    for drop in tert_neg_lines:
        p_sub = m.HayflickParams.fit(
            sturm, {ln: (0.0 if ln == drop else 1.0) for ln in lines}
        )
        s_kor = score_korea_prospective(korea, p_sub, include_local_ridge=False)
        for k, vals in kor_train_omit.items():
            vals.append(s_kor["gains"][k])

    kor_test_omit = {k: [] for k in kor_keys}
    n_kor = len(korea)
    for j in range(n_kor):
        dw = np.ones(n_kor, float)
        dw[j] = 0.0
        s_kor = score_korea_prospective(
            korea, frozen, donor_weights=dw, include_local_ridge=False
        )
        for k, vals in kor_test_omit.items():
            vals.append(s_kor["gains"][k])

    rng2 = np.random.default_rng(6402)
    kor_boot = {k: [] for k in kor_keys}
    valid2 = 0
    for _ in range(5000):
        c_st = np.bincount(
            rng2.integers(len(lines), size=len(lines)), minlength=len(lines)
        )
        if (
            np.count_nonzero(c_st[[i for i, l in enumerate(lines) if l != "HEK293"]])
            < 1
        ):
            continue
        valid2 += 1
        p_b = m.HayflickParams.fit(
            sturm, {ln: float(c_st[i]) for i, ln in enumerate(lines)}
        )
        dw_b = np.bincount(rng2.integers(n_kor, size=n_kor), minlength=n_kor).astype(
            float
        )
        s_b = score_korea_prospective(
            korea, p_b, donor_weights=dw_b, include_local_ridge=False
        )
        for k, vals in kor_boot.items():
            vals.append(s_b["gains"][k])

    kor["sturm_train_omission_min"] = {
        k: float(min(v)) for k, v in kor_train_omit.items()
    }
    kor["korea_test_omission_min"] = {
        k: float(min(v)) for k, v in kor_test_omit.items()
    }
    kor["bootstrap"] = {
        "draws": 5000,
        "valid": valid2,
        "intervals": {
            k: [float(v) for v in np.percentile(vals, [2.5, 97.5])]
            for k, vals in kor_boot.items()
        },
    }

    # 3. Two-country division-state transfer (Korea + Czech Republic)
    div_two = score_known_divisions_two_countries(korea, czech, frozen)
    kor_div_train_omit, cze_div_train_omit = [], []
    for drop in tert_neg_lines:
        p_sub = m.HayflickParams.fit(
            sturm, {ln: (0.0 if ln == drop else 1.0) for ln in lines}
        )
        s_two = score_known_divisions_two_countries(korea, czech, p_sub)
        kor_div_train_omit.append(s_two["korea"]["gains"]["repeat_last"])
        cze_div_train_omit.append(s_two["czech"]["gains"]["repeat_p2"])

    n_cze = len(czech)
    cze_test_omit = []
    for j in range(n_cze):
        cw = np.ones(n_cze, float)
        cw[j] = 0.0
        s_two = score_known_divisions_two_countries(korea, czech, frozen, cw=cw)
        cze_test_omit.append(s_two["czech"]["gains"]["repeat_p2"])

    rng3 = np.random.default_rng(6403)
    kor_div_boot, cze_div_boot = [], []
    for _ in range(5000):
        c_st = np.bincount(
            rng3.integers(len(lines), size=len(lines)), minlength=len(lines)
        )
        if (
            np.count_nonzero(c_st[[i for i, l in enumerate(lines) if l != "HEK293"]])
            < 1
        ):
            continue
        p_b = m.HayflickParams.fit(
            sturm, {ln: float(c_st[i]) for i, ln in enumerate(lines)}
        )
        kw_b = np.bincount(rng3.integers(n_kor, size=n_kor), minlength=n_kor).astype(
            float
        )
        cw_b = np.bincount(rng3.integers(n_cze, size=n_cze), minlength=n_cze).astype(
            float
        )
        s_b = score_known_divisions_two_countries(korea, czech, p_b, kw=kw_b, cw=cw_b)
        kor_div_boot.append(s_b["korea"]["gains"]["repeat_last"])
        cze_div_boot.append(s_b["czech"]["gains"]["repeat_p2"])

    div_two["korea"]["sturm_train_omission_min_vs_repeat_last"] = float(
        min(kor_div_train_omit)
    )
    div_two["korea"]["bootstrap_vs_repeat_last"] = [
        float(v) for v in np.percentile(kor_div_boot, [2.5, 97.5])
    ]
    div_two["czech"]["sturm_train_omission_min_vs_repeat_p2"] = float(
        min(cze_div_train_omit)
    )
    div_two["czech"]["czech_test_omission_min_vs_repeat_p2"] = float(min(cze_test_omit))
    div_two["czech"]["bootstrap_vs_repeat_p2"] = [
        float(v) for v in np.percentile(cze_div_boot, [2.5, 97.5])
    ]

    # Pre-registered three-gate pass criteria
    pass_usa = usa_passes(usa)

    k_sc = kor["scores"]
    k_req = (
        "repeat_last",
        "repeat_average",
        "own_trend",
        "sturm_calendar_drift",
        "sturm_linear_division",
    )
    pass_korea = bool(
        all(
            k_sc["hayflick_gated"]["donor_mse"] < k_sc[k]["donor_mse"]
            and k_sc["hayflick_gated"]["donor_mae"] < k_sc[k]["donor_mae"]
            for k in k_req
        )
        and kor["donors_improved"]["vs_repeat_average"] >= 10
        and kor["donors_improved"]["vs_sturm_calendar_drift"] >= 10
        and all(v > 0.0 for v in kor["sturm_train_omission_min"].values())
        and all(v > 0.0 for v in kor["korea_test_omission_min"].values())
        and all(
            kor["bootstrap"]["intervals"][k][0] > 0.0
            for k in ("repeat_last", "repeat_average", "sturm_calendar_drift")
        )
    )

    pass_two_div = bool(
        div_two["korea"]["gains"]["repeat_last"] > 0.0
        and div_two["czech"]["gains"]["repeat_p2"] > 0.0
        and div_two["korea"]["sturm_train_omission_min_vs_repeat_last"] > 0.0
        and div_two["czech"]["sturm_train_omission_min_vs_repeat_p2"] > 0.0
    )

    return {
        "plan": PLAN,
        "frozen_sturm_params": {
            "beta_div": frozen.beta_div,
            "d_max": frozen.d_max,
            "beta_cal": frozen.beta_cal,
            "beta_pas": frozen.beta_pas,
        },
        "usa_sturm": {**usa, "passes": pass_usa},
        "korea_prospective": {**kor, "passes": pass_korea},
        "two_country_known_divisions": {**div_two, "passes": pass_two_div},
        "passes": bool(pass_usa and pass_korea and pass_two_div),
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
