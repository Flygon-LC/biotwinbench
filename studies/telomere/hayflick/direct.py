"""Independent augmented-least-squares verifier for three-country Hayflick archives."""

import math

import numpy as np

PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)


def direct_origin_slope(steps, changes):
    c = np.asarray(steps, float)
    y = np.asarray(changes, float)
    denom = float(c @ c)
    if denom <= 1e-12:
        return 0.0
    return min(0.0, float((c @ y) / denom))


def direct_ridge(xt, yt, xe, penalty, weights):
    w = np.asarray(weights, float)
    wn = w / float(np.sum(w))
    my = float(wn @ yt)
    mx = wn @ xt
    sd = np.sqrt(wn @ ((xt - mx) ** 2))
    sd = np.where(sd < 1e-12, 1.0, sd)
    zt = (xt - mx) / sd
    sqw = np.sqrt(wn)
    p = xt.shape[1]
    aug_x = np.vstack([zt * sqw[:, None], math.sqrt(penalty) * np.eye(p)])
    aug_y = np.concatenate([(yt - my) * sqw, np.zeros(p)])
    beta, *_ = np.linalg.lstsq(aug_x, aug_y, rcond=None)
    return my + ((xe - mx) / sd) @ beta


def direct_tune_ridge(x_rows, y_rows, groups, row_weights):
    x = np.asarray(x_rows, float)
    y = np.asarray(y_rows, float)
    g = np.asarray(groups)
    rw = np.asarray(row_weights, float)
    active = list(dict.fromkeys(g.tolist()))
    best_p = PENALTIES[2]
    best_score = float("inf")
    for p in PENALTIES:
        num, den = 0.0, 0.0
        for held in active:
            tr = g != held
            va = g == held
            pred = direct_ridge(x[tr], y[tr], x[va], p, rw[tr])
            num += float(np.sum(rw[va] * (pred - y[va]) ** 2))
            den += float(np.sum(rw[va]))
        if num / den < best_score - 1e-12:
            best_score = num / den
            best_p = p
    return best_p


def fit_direct_params(trajs):
    dc, dy, cc, cy, pc, py, pdls = [], [], [], [], [], [], []
    for tr in trajs:
        p0 = tr["points"][0]
        y0 = math.log(p0[3])
        for pk in tr["points"][1:]:
            dly = math.log(pk[3]) - y0
            cc.append(pk[0] - p0[0])
            cy.append(dly)
            pc.append(pk[1] - p0[1])
            py.append(dly)
            if tr["tert"] == 0:
                dc.append(pk[2] - p0[2])
                dy.append(dly)
        if tr["tert"] == 0:
            pdls.extend(p[2] for p in tr["points"])
    return (
        direct_origin_slope(dc, dy),
        float(np.percentile(pdls, 95.0)),
        direct_origin_slope(cc, cy),
        direct_origin_slope(pc, py),
    )


def check(raw_data, results_doc, cancel_doc):
    sturm, korea, czech = raw_data
    diffs = []

    def rec(a, b):
        diffs.append(abs(float(a) - float(b)))

    # 1. Verify frozen Sturm parameters
    b_div, d_max, b_cal, b_pas = fit_direct_params(sturm)
    fp = results_doc["frozen_sturm_params"]
    rec(b_div, fp["beta_div"])
    rec(d_max, fp["d_max"])
    rec(b_cal, fp["beta_cal"])
    rec(b_pas, fp["beta_pas"])

    # 2. Verify all 9 USA Sturm leave-one-line-out trajectory MSEs + division MSEs
    lines = sorted({t["line"] for t in sturm})
    u_mses = {
        k: []
        for k in (
            "hayflick_gated",
            "hayflick_ungated",
            "linear_gated",
            "calendar_drift",
            "prospective_ridge",
            "repeat_last",
            "repeat_average",
            "own_trend",
            "single_anchor_hayflick",
        )
    }
    u_div_hay, u_div_lin = [], []

    for held in lines:
        tr_set = [t for t in sturm if t["line"] != held]
        he_set = [t for t in sturm if t["line"] == held]
        bd, dm, bc, _ = fit_direct_params(tr_set)
        ages = [t["age"] for t in tr_set if t["age"] is not None]
        m_age = float(np.mean(ages))

        xt_l, yt_l, gt_l, rw_l = [], [], [], []
        for t in tr_set:
            p1, p2 = t["points"][0], t["points"][1]
            y1, y2 = math.log(p1[3]), math.log(p2[3])
            r0 = (
                0.0
                if t["arrested"]
                else float(np.clip((p2[2] - p1[2]) / (p2[0] - p1[0]), 0.0, 2.0))
            )
            fut = t["points"][2:]
            for pk in fut:
                xt_l.append(
                    [
                        y2,
                        y2 - y1,
                        p2[2],
                        r0,
                        pk[0] - p2[0],
                        m_age if t["age"] is None else t["age"],
                        t["female"],
                    ]
                )
                yt_l.append(math.log(pk[3]) - y2)
                gt_l.append(t["line"])
                rw_l.append(1.0 / len(fut))
        xt_a, yt_a, rw_a = (
            np.asarray(xt_l, float),
            np.asarray(yt_l, float),
            np.asarray(rw_l, float),
        )
        pen = direct_tune_ridge(xt_a, yt_a, gt_l, rw_a)

        for t in he_set:
            p1, p2 = t["points"][0], t["points"][1]
            y1, y2 = math.log(p1[3]), math.log(p2[3])
            fut = t["points"][2:]
            ft = np.array([p[0] for p in fut], float)
            true_dd = np.maximum(0.0, np.array([p[2] - p2[2] for p in fut], float))
            yk = np.array([math.log(p[3]) for p in fut], float)
            r0 = (
                0.0
                if t["arrested"]
                else float(np.clip((p2[2] - p1[2]) / (p2[0] - p1[0]), 0.0, 2.0))
            )
            dt = ft - p2[0]
            dd_lin = r0 * dt
            rem = max(5.0, dm - p2[2])
            dd_sat = (
                dd_lin
                if (t["arrested"] or r0 <= 0.0)
                else rem * (1.0 - np.exp(-r0 * dt / rem))
            )
            dd_gated = dd_lin if t["tert"] == 1 else dd_sat
            u_div_hay.append(float(np.mean((dd_gated - true_dd) ** 2)))
            u_div_lin.append(float(np.mean((dd_lin - true_dd) ** 2)))

            d12 = max(0.0, p2[2] - p1[2])
            eff = 0.0 if t["tert"] == 1 else bd
            anc_g = 0.5 * ((y1 + eff * d12) + y2)
            anc_u = 0.5 * ((y1 + bd * d12) + y2)
            anc_c = 0.5 * ((y1 + bc * (p2[0] - p1[0])) + y2)
            age_e = m_age if t["age"] is None else t["age"]
            xe = np.column_stack(
                [
                    np.full(len(fut), y2),
                    np.full(len(fut), y2 - y1),
                    np.full(len(fut), p2[2]),
                    np.full(len(fut), r0),
                    dt,
                    np.full(len(fut), age_e),
                    np.full(len(fut), t["female"]),
                ]
            )
            preds = {
                "hayflick_gated": anc_g + eff * dd_gated,
                "hayflick_ungated": anc_u + bd * dd_sat,
                "linear_gated": anc_g + eff * dd_lin,
                "calendar_drift": anc_c + bc * dt,
                "prospective_ridge": y2 + direct_ridge(xt_a, yt_a, xe, pen, rw_a),
                "repeat_last": np.full(len(fut), y2),
                "repeat_average": np.full(len(fut), 0.5 * (y1 + y2)),
                "own_trend": y2 + ((y2 - y1) / (p2[0] - p1[0])) * dt,
                "single_anchor_hayflick": y2 + eff * dd_gated,
            }
            for k, pr in preds.items():
                u_mses[k].append(float(np.mean((pr - yk) ** 2)))

    for k, vals in u_mses.items():
        rec(np.mean(vals), results_doc["usa_sturm"]["scores"][k]["traj_mse"])
    rec(np.mean(u_div_hay), cancel_doc["usa_division_kinematics"]["hayflick_div_mse"])
    rec(np.mean(u_div_lin), cancel_doc["usa_division_kinematics"]["linear_div_mse"])

    # 3. Verify all 9 South Korea prospective MSEs + 4 known-division MSEs + decomposition
    k_mses = {
        k: []
        for k in (
            "hayflick_gated",
            "sturm_linear_division",
            "sturm_calendar_drift",
            "repeat_last",
            "repeat_average",
            "own_trend",
            "single_anchor_hayflick",
        )
    }
    k_known, k_pas = [], []
    k_div_hay, k_div_lin, k_cross_hay, k_cross_lin = [], [], [], []

    x7, x8, yr, grp, rw = [], [], [], [], []
    for d in korea:
        p1, p3 = d["points"][0], d["points"][1]
        y1, y3 = math.log(p1[3]), math.log(p3[3])
        ta_m = 0.5 * (math.log(p1[4]) + math.log(p3[4]))
        r0 = float(np.clip((p3[2] - p1[2]) / (p3[0] - p1[0]), 0.0, 2.0))
        fut = d["points"][2:]
        dt = np.array([p[0] - p3[0] for p in fut], float)
        true_dd = np.maximum(0.0, np.array([p[2] - p3[2] for p in fut], float))
        fp_step = np.array([p[1] - p3[1] for p in fut], float)
        yk = np.array([math.log(p[3]) for p in fut], float)

        dd_lin = r0 * dt
        rem = max(5.0, d_max - p3[2])
        dd_hay = dd_lin if r0 <= 0.0 else rem * (1.0 - np.exp(-r0 * dt / rem))
        k_div_hay.append(float(np.mean((dd_hay - true_dd) ** 2)))
        k_div_lin.append(float(np.mean((dd_lin - true_dd) ** 2)))

        d13 = max(0.0, p3[2] - p1[2])
        anc_d = 0.5 * ((y1 + b_div * d13) + y3)
        anc_c = 0.5 * ((y1 + b_cal * (p3[0] - p1[0])) + y3)
        anc_p = 0.5 * ((y1 + b_pas * (p3[1] - p1[1])) + y3)

        y_star = anc_d + b_div * true_dd
        k_known.append(float(np.mean((y_star - yk) ** 2)))
        k_pas.append(float(np.mean((anc_p + b_pas * fp_step - yk) ** 2)))
        k_cross_hay.append(
            float(2.0 * np.mean((b_div * (dd_hay - true_dd)) * (y_star - yk)))
        )
        k_cross_lin.append(
            float(2.0 * np.mean((b_div * (dd_lin - true_dd)) * (y_star - yk)))
        )

        k_mses["hayflick_gated"].append(
            float(np.mean((anc_d + b_div * dd_hay - yk) ** 2))
        )
        k_mses["sturm_linear_division"].append(
            float(np.mean((anc_d + b_div * dd_lin - yk) ** 2))
        )
        k_mses["sturm_calendar_drift"].append(
            float(np.mean((anc_c + b_cal * dt - yk) ** 2))
        )
        k_mses["repeat_last"].append(float(np.mean((y3 - yk) ** 2)))
        k_mses["repeat_average"].append(float(np.mean((0.5 * (y1 + y3) - yk) ** 2)))
        k_mses["own_trend"].append(
            float(np.mean((y3 + ((y3 - y1) / (p3[0] - p1[0])) * dt - yk) ** 2))
        )
        k_mses["single_anchor_hayflick"].append(
            float(np.mean((y3 + b_div * dd_hay - yk) ** 2))
        )

        for pk in fut:
            row = [y3, y3 - y1, p3[2], r0, pk[0] - p3[0], d["age"], d["female"]]
            x7.append(row)
            x8.append([*row, ta_m])
            yr.append(math.log(pk[3]) - y3)
            grp.append(d["id"])
            rw.append(1.0 / len(fut))

    x7_a, x8_a, yr_a, rw_a = (
        np.asarray(x7, float),
        np.asarray(x8, float),
        np.asarray(yr, float),
        np.asarray(rw, float),
    )
    for key, xm in [
        ("local_prospective_ridge", x7_a),
        ("local_telomerase_ridge", x8_a),
    ]:
        ms = []
        for d in korea:
            tr_m = np.array([g != d["id"] for g in grp])
            va_m = ~tr_m
            gt = [grp[i] for i in np.flatnonzero(tr_m)]
            pen = direct_tune_ridge(xm[tr_m], yr_a[tr_m], gt, rw_a[tr_m])
            y3 = math.log(d["points"][1][3])
            yk = np.array([math.log(p[3]) for p in d["points"][2:]], float)
            pr = y3 + direct_ridge(xm[tr_m], yr_a[tr_m], xm[va_m], pen, rw_a[tr_m])
            ms.append(float(np.mean((pr - yk) ** 2)))
        rec(np.mean(ms), results_doc["korea_prospective"]["scores"][key]["donor_mse"])

    for k, vals in k_mses.items():
        rec(np.mean(vals), results_doc["korea_prospective"]["scores"][k]["donor_mse"])
    rec(
        np.mean(k_known),
        results_doc["two_country_known_divisions"]["korea"]["scores"][
            "known_division_gated"
        ]["donor_mse"],
    )
    rec(
        np.mean(k_pas),
        results_doc["two_country_known_divisions"]["korea"]["scores"][
            "sturm_passage_drift"
        ]["donor_mse"],
    )
    rec(
        np.mean(k_div_hay),
        cancel_doc["korea_audit"]["division_kinematics"]["models"]["hayflick_gated"][
            "donor_div_mse"
        ],
    )
    rec(
        np.mean(k_div_lin),
        cancel_doc["korea_audit"]["division_kinematics"]["models"][
            "sturm_linear_division"
        ]["donor_div_mse"],
    )
    rec(
        np.mean(k_cross_hay),
        cancel_doc["korea_audit"]["three_term_log_tl_decomposition"]["hayflick_gated"][
            "bias_cancellation_cross_term"
        ],
    )
    rec(
        np.mean(k_cross_lin),
        cancel_doc["korea_audit"]["three_term_log_tl_decomposition"][
            "sturm_linear_division"
        ]["bias_cancellation_cross_term"],
    )

    # 4. Verify Czech Republic known-division MSEs
    c_kn, c_pa, c_rp = [], [], []
    for lin in czech:
        y2, y7 = math.log(lin["ts_p2"]), math.log(lin["ts_p7"])
        dpd = max(0.0, lin["pd_p7"] - lin["pd_p2"])
        c_kn.append((y2 + b_div * dpd - y7) ** 2)
        c_pa.append((y2 + b_pas * 5.0 - y7) ** 2)
        c_rp.append((y2 - y7) ** 2)
    cs = results_doc["two_country_known_divisions"]["czech"]["scores"]
    rec(np.mean(c_kn), cs["known_division_gated"]["donor_mse"])
    rec(np.mean(c_pa), cs["sturm_passage_drift"]["donor_mse"])
    rec(np.mean(c_rp), cs["repeat_p2"]["donor_mse"])

    max_diff = max(diffs)
    if max_diff > 1e-9:
        raise ValueError(f"Direct solver mismatch: {max_diff}")
    return len(diffs), max_diff
