"""Independent direct augmented-least-squares verifier for gate archives."""

import math

import numpy as np


def direct_origin_slope(x, y):
    c = np.asarray(x, float)
    d = np.asarray(y, float)
    denom = float(c @ c)
    if denom <= 1e-12:
        return 0.0
    return min(0.0, float((c @ d) / denom))


def direct_ridge(xt, yt, xe, penalty, weights):
    w = np.asarray(weights, float)
    wn = w / np.sum(w)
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


def val_for(pt, assay):
    if assay == "dnamtl":
        return pt[3]
    if assay == "pcdnamtl":
        return pt[4]
    return math.log(pt[5])


def check(raw_data, results_doc, decel_doc):
    sturm, gse268, gse227 = raw_data
    diffs = []

    def rec(a, b):
        diffs.append(abs(float(a) - float(b)))

    # 1. Verify full Sturm frozen rates
    dc, dy, ac, ay, cc, cy, pc, py = [], [], [], [], [], [], [], []
    for tr in sturm:
        p0 = tr["points"][0]
        for pk in tr["points"][1:]:
            d_y = pk[3] - p0[3]
            ac.append(pk[2] - p0[2])
            ay.append(d_y)
            cc.append(pk[0] - p0[0])
            cy.append(d_y)
            pc.append(pk[1] - p0[1])
            py.append(d_y)
            if tr["tert"] == 0:
                dc.append(pk[2] - p0[2])
                dy.append(d_y)
    beta_div = direct_origin_slope(dc, dy)
    beta_all = direct_origin_slope(ac, ay)
    beta_cal = direct_origin_slope(cc, cy)
    beta_pas = direct_origin_slope(pc, py)
    fr = results_doc["frozen_sturm_rates"]
    rec(beta_div, fr["beta_div"])
    rec(beta_all, fr["beta_all_div"])
    rec(beta_cal, fr["beta_cal"])
    rec(beta_pas, fr["beta_pas"])

    # 2. Verify GSE268145 zero-shot MSEs independently
    eff_b = beta_div * gse268["coverage"]
    for tr in gse268["trajectories"]:
        pts = tr["points"]
        p1, p2 = pts[0], pts[1]
        fut = pts[2:]
        d12 = p2[0] - p1[0]
        fp = np.array([p[0] - p2[0] for p in fut], float)
        yk = np.array([p[1] for p in fut], float)
        rate_g = 0.0 if tr["tert"] == 1 else eff_b
        anc_g = 0.5 * ((p1[1] + rate_g * d12) + p2[1])
        pred_g = anc_g + rate_g * fp
        anc_u = 0.5 * ((p1[1] + eff_b * d12) + p2[1])
        pred_u = anc_u + eff_b * fp
        saved = results_doc["gse268145"]["by_trajectory"][tr["id"]]["mse"]
        rec(np.mean((pred_g - yk) ** 2), saved["gated_division"])
        rec(np.mean((pred_u - yk) ** 2), saved["ungated_division"])
        rec(np.mean((0.5 * (p1[1] + p2[1]) - yk) ** 2), saved["repeat_average"])

    # 3. Verify GSE227160 donor MSEs independently
    conds = ("Middle_passaged", "RS", "IRR_SIPS", "Dox_SIPS")
    dm_g, dm_y, dm_s = [], [], []
    for d in gse227["donors"]:
        y0 = d["states"]["Young"]
        rs = d["rs_doublings"]
        obs = np.array([d["states"][c] for c in conds], float)
        pg = y0 + beta_div * np.array([0.5 * rs, rs, 0.0, 0.0])
        ps = y0 + beta_div * np.array([0.5 * rs, rs, rs, rs])
        dm_g.append(np.mean((pg - obs) ** 2))
        dm_y.append(np.mean((y0 - obs) ** 2))
        dm_s.append(np.mean((ps - obs) ** 2))
    s3 = results_doc["gse227160"]["scores"]
    rec(np.mean(dm_g), s3["gated_division"]["donor_mse"])
    rec(np.mean(dm_y), s3["repeat_young"]["donor_mse"])
    rec(np.mean(dm_s), s3["generic_senescence"]["donor_mse"])

    # 4. Verify Sturm leave-one-line-out Hayflick & step-informed MSEs across all 3 assays
    lines = sorted({t["line"] for t in sturm})
    for assay in ("log_ts", "pcdnamtl", "dnamtl"):
        hmse, kmse, l_mse = [], [], []
        for held in lines:
            tr_set = [t for t in sturm if t["line"] != held]
            he_set = [t for t in sturm if t["line"] == held]
            td_c, td_y, pdls = [], [], []
            for t in tr_set:
                if t["tert"] == 0:
                    p0 = t["points"][0]
                    l0 = val_for(p0, assay)
                    pdls.extend(p[2] for p in t["points"])
                    for pk in t["points"][1:]:
                        td_c.append(pk[2] - p0[2])
                        td_y.append(val_for(pk, assay) - l0)
            b_fold = direct_origin_slope(td_c, td_y)
            d_max = float(np.percentile(pdls, 95.0))
            for t in he_set:
                p1, p2 = t["points"][0], t["points"][1]
                l1, l2 = val_for(p1, assay), val_for(p2, assay)
                fut = t["points"][2:]
                ft = np.array([p[0] for p in fut], float)
                fd_act = np.maximum(0.0, np.array([p[2] - p2[2] for p in fut], float))
                yk = np.array([val_for(p, assay) for p in fut], float)
                r0 = (
                    0.0
                    if t["arrested"]
                    else float(np.clip((p2[2] - p1[2]) / (p2[0] - p1[0]), 0.0, 2.0))
                )
                fd_lin = r0 * (ft - p2[0])
                if t["tert"] == 1 or t["arrested"] or r0 <= 0.0:
                    fd_hay = fd_lin
                else:
                    rem = max(5.0, d_max - p2[2])
                    fd_hay = rem * (1.0 - np.exp(-r0 * (ft - p2[0]) / rem))
                eff = 0.0 if t["tert"] == 1 else b_fold
                anc = 0.5 * ((l1 + eff * max(0.0, p2[2] - p1[2])) + l2)
                hmse.append(float(np.mean((anc + eff * fd_hay - yk) ** 2)))
                kmse.append(float(np.mean((anc + eff * fd_act - yk) ** 2)))
                l_mse.append(float(np.mean((anc + eff * fd_lin - yk) ** 2)))

        rec(
            np.mean(l_mse),
            results_doc["sturm"][assay]["scores"]["gated_division"]["traj_mse"],
        )
        rec(
            np.mean(hmse),
            decel_doc["assays"][assay]["scores"]["hayflick_gated"]["traj_mse"],
        )
        rec(
            np.mean(kmse),
            decel_doc["assays"][assay]["scores"]["known_division_gated"]["traj_mse"],
        )

    max_diff = max(diffs)
    if max_diff > 1e-9:
        raise ValueError(f"Direct solver mismatch: {max_diff}")
    return len(diffs), max_diff
