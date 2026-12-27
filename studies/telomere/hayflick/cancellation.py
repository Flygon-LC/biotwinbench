"""Execute the post-scoring division-kinematics and bias-cancellation audit."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_hayflick as m

from .evaluate import HERE, pct_gain
from .sources import read

PLAN = "bd964f419cf43a3a904e8602193b6c10244b1241eb4820a880babf2c9c19f4b8"
TAU_PDL = 20.0


def fit_age_ceiling(trajectories, line_weights=None):
    """Fit nonpositive OLS slope of each TERT- line's max observed PDL on donor age."""
    lw = {} if line_weights is None else line_weights
    by_line = {}
    for tr in trajectories:
        if tr["tert"] != 0 or tr["age"] is None:
            continue
        ln = tr["line"]
        w = float(lw.get(ln, 1.0))
        if w <= 0:
            continue
        mx = max(p[2] for p in tr["points"])
        if ln not in by_line or mx > by_line[ln][1]:
            by_line[ln] = (float(tr["age"]), float(mx), w)
    if len(by_line) < 2:
        return 60.0, 0.0
    ages = np.array([v[0] for v in by_line.values()], float)
    max_pdl = np.array([v[1] for v in by_line.values()], float)
    ws = np.array([v[2] for v in by_line.values()], float)
    wn = ws / float(np.sum(ws))
    ma = float(wn @ ages)
    mp = float(wn @ max_pdl)
    var_a = float(wn @ ((ages - ma) ** 2))
    slope = (
        0.0
        if var_a <= 1e-12
        else min(0.0, float((wn @ ((ages - ma) * (max_pdl - mp))) / var_a))
    )
    intercept = mp - slope * ma
    return float(intercept), float(slope)


def project_with_ceiling(
    params, t1, t2, d1, d2, future_times, ceiling, tert_gate=0, arrested=False
):
    r0 = params.velocity(t1, t2, d1, d2, arrested=arrested)
    dt = np.asarray(future_times, float) - float(t2)
    if tert_gate == 1 or arrested or r0 <= 0.0:
        return r0 * dt
    d_rem = max(5.0, float(ceiling) - float(d2))
    return d_rem * (1.0 - np.exp(-r0 * dt / d_rem))


def empirical_rates(sturm, korea, czech):
    us_rates = []
    for tr in sturm:
        if tr["tert"] != 0 or tr["arrested"]:
            continue
        p0, pn = tr["points"][0], tr["points"][-1]
        dd = pn[2] - p0[2]
        if dd > 1.0:
            us_rates.append((math.log(pn[3]) - math.log(p0[3])) / dd)

    kor_p13, kor_post, kor_full, kor_last_pdl = [], [], [], []
    for d in korea:
        p1, p3, pn = d["points"][0], d["points"][1], d["points"][-1]
        kor_last_pdl.append(pn[2])
        kor_p13.append((math.log(p3[3]) - math.log(p1[3])) / (p3[2] - p1[2]))
        kor_full.append((math.log(pn[3]) - math.log(p1[3])) / (pn[2] - p1[2]))
        for pk in d["points"][2:]:
            kor_post.append((math.log(pk[3]) - math.log(p3[3])) / (pk[2] - p3[2]))

    cze_rates = [
        (math.log(c["ts_p7"]) - math.log(c["ts_p2"])) / (c["pd_p7"] - c["pd_p2"])
        for c in czech
    ]

    def summary(arr):
        a = np.asarray(arr, float)
        return {
            "n": len(a),
            "mean": float(np.mean(a)),
            "median": float(np.median(a)),
            "iqr": [float(v) for v in np.percentile(a, [25.0, 75.0])],
        }

    return {
        "usa_sturm_dividing_trajectories": summary(us_rates),
        "czech_dental_pulp_lineages": summary(cze_rates),
        "korea_prefix_p1_to_p3": summary(kor_p13),
        "korea_future_p3_to_pk": summary(kor_post),
        "korea_full_p1_to_last": summary(kor_full),
        "korea_last_paired_cpdl": summary(kor_last_pdl),
    }


def score_usa_divisions_and_eb(sturm):
    lines = sorted({t["line"] for t in sturm})
    div_hay, div_lin, bias_hay, bias_lin = [], [], [], []
    dividing_wins, dividing_total = 0, 0
    eb_mse, single_mse, hay_mse = [], [], []

    for held in lines:
        train_w = {ln: (0.0 if ln == held else 1.0) for ln in lines}
        params = m.HayflickParams.fit(sturm, train_w)
        for tr in [t for t in sturm if t["line"] == held]:
            p1, p2 = tr["points"][0], tr["points"][1]
            fut = tr["points"][2:]
            ft = np.array([p[0] for p in fut], float)
            true_dd = np.maximum(0.0, np.array([p[2] - p2[2] for p in fut], float))
            yk = np.array([math.log(p[3]) for p in fut], float)

            dd_h, _ = params.project_divisions(
                p1[0], p2[0], p1[2], p2[2], ft, tr["tert"], tr["arrested"], True
            )
            dd_l, _ = params.project_divisions(
                p1[0], p2[0], p1[2], p2[2], ft, tr["tert"], tr["arrested"], False
            )
            mh = float(np.mean((dd_h - true_dd) ** 2))
            ml = float(np.mean((dd_l - true_dd) ** 2))
            div_hay.append(mh)
            div_lin.append(ml)
            bias_hay.append(float(np.mean(dd_h - true_dd)))
            bias_lin.append(float(np.mean(dd_l - true_dd)))
            if tr["tert"] == 0 and not tr["arrested"]:
                dividing_total += 1
                if mh < ml:
                    dividing_wins += 1

            y1, y2 = math.log(p1[3]), math.log(p2[3])
            d12 = max(0.0, p2[2] - p1[2])
            if tr["tert"] == 1:
                beta_eb = 0.0
            else:
                beta_eb = min(
                    0.0, (TAU_PDL * params.beta_div + (y2 - y1)) / (TAU_PDL + d12)
                )
            pred_eb = y2 + beta_eb * dd_h
            pred_single = params.forecast_from_prefix(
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
            )
            pred_hay = params.forecast_from_prefix(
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
            )
            eb_mse.append(float(np.mean((pred_eb - yk) ** 2)))
            single_mse.append(float(np.mean((pred_single - yk) ** 2)))
            hay_mse.append(float(np.mean((pred_hay - yk) ** 2)))

    mh_avg = float(np.mean(div_hay))
    ml_avg = float(np.mean(div_lin))
    return {
        "hayflick_div_mse": mh_avg,
        "hayflick_div_rmse": float(math.sqrt(mh_avg)),
        "hayflick_div_bias": float(np.mean(bias_hay)),
        "linear_div_mse": ml_avg,
        "linear_div_rmse": float(math.sqrt(ml_avg)),
        "linear_div_bias": float(np.mean(bias_lin)),
        "div_mse_reduction_pct": float(pct_gain(ml_avg, mh_avg)),
        "dividing_tert_neg_improved": dividing_wins,
        "dividing_tert_neg_total": dividing_total,
        "log_ts_traj_mse": {
            "hayflick_gated_denoised": float(np.mean(hay_mse)),
            "single_anchor_hayflick": float(np.mean(single_mse)),
            "empirical_bayes_single_anchor": float(np.mean(eb_mse)),
        },
    }


def score_korea_decomposition(korea, params, age_ceil, donor_weights=None):
    dw = (
        np.ones(len(korea), float)
        if donor_weights is None
        else np.asarray(donor_weights, float)
    )
    dw = dw / float(np.sum(dw))
    a0, a1 = age_ceil

    div_mse = {
        "hayflick_gated": [],
        "sturm_linear_division": [],
        "age_hayflick_gated": [],
    }
    div_bias = {
        "hayflick_gated": [],
        "sturm_linear_division": [],
        "age_hayflick_gated": [],
    }
    decomp = {
        k: {
            "total_mse": [],
            "div_term": [],
            "known_div_mse": [],
            "cross_term": [],
            "identity_gap": [],
        }
        for k in ("hayflick_gated", "sturm_linear_division", "age_hayflick_gated")
    }
    anchor_shifts = []
    eb_hay_mse, eb_age_mse, single_age_mse = [], [], []

    for d in korea:
        p1, p3 = d["points"][0], d["points"][1]
        y1, y3 = math.log(p1[3]), math.log(p3[3])
        d13 = max(0.0, p3[2] - p1[2])
        fut = d["points"][2:]
        ft = np.array([pt[0] for pt in fut], float)
        true_dd = np.maximum(0.0, np.array([pt[2] - p3[2] for pt in fut], float))
        yk = np.array([math.log(pt[3]) for pt in fut], float)

        y0 = 0.5 * ((y1 + params.beta_div * d13) + y3)
        anchor_shifts.append(float(y0 - y3))
        y_star = y0 + params.beta_div * true_dd
        e_rate = y_star - yk

        c_age = float(np.clip(a0 + a1 * d["age"], 10.0, params.d_max))
        dd_map = {
            "hayflick_gated": params.project_divisions(
                p1[0], p3[0], p1[2], p3[2], ft, 0, False, True
            )[0],
            "sturm_linear_division": params.project_divisions(
                p1[0], p3[0], p1[2], p3[2], ft, 0, False, False
            )[0],
            "age_hayflick_gated": project_with_ceiling(
                params, p1[0], p3[0], p1[2], p3[2], ft, c_age, 0, False
            ),
        }

        for name, dd_hat in dd_map.items():
            div_mse[name].append(float(np.mean((dd_hat - true_dd) ** 2)))
            div_bias[name].append(float(np.mean(dd_hat - true_dd)))
            y_hat = y0 + params.beta_div * dd_hat
            e_div = params.beta_div * (dd_hat - true_dd)
            tot = float(np.mean((y_hat - yk) ** 2))
            dt_term = float(np.mean(e_div**2))
            rt_term = float(np.mean(e_rate**2))
            cx_term = float(2.0 * np.mean(e_div * e_rate))
            decomp[name]["total_mse"].append(tot)
            decomp[name]["div_term"].append(dt_term)
            decomp[name]["known_div_mse"].append(rt_term)
            decomp[name]["cross_term"].append(cx_term)
            decomp[name]["identity_gap"].append(
                abs(tot - (dt_term + rt_term + cx_term))
            )

        beta_eb = min(0.0, (TAU_PDL * params.beta_div + (y3 - y1)) / (TAU_PDL + d13))
        eb_hay_mse.append(
            float(np.mean((y3 + beta_eb * dd_map["hayflick_gated"] - yk) ** 2))
        )
        eb_age_mse.append(
            float(np.mean((y3 + beta_eb * dd_map["age_hayflick_gated"] - yk) ** 2))
        )
        single_age_mse.append(
            float(
                np.mean((y3 + params.beta_div * dd_map["age_hayflick_gated"] - yk) ** 2)
            )
        )

    max_gap = max(max(v["identity_gap"]) for v in decomp.values())
    if max_gap > 1e-14:
        raise ValueError(f"Three-term identity gap too large: {max_gap}")

    kinematics = {}
    for name, m_vals in div_mse.items():
        ms = float(np.sum(dw * np.asarray(m_vals)))
        kinematics[name] = {
            "donor_div_mse": ms,
            "donor_div_rmse": float(math.sqrt(ms)),
            "donor_div_bias": float(np.sum(dw * np.asarray(div_bias[name]))),
        }

    hay_vs_lin_wins = sum(
        1
        for i in range(len(korea))
        if div_mse["hayflick_gated"][i] < div_mse["sturm_linear_division"][i]
    )
    age_vs_hay_wins = sum(
        1
        for i in range(len(korea))
        if div_mse["age_hayflick_gated"][i] < div_mse["hayflick_gated"][i]
    )

    terms = {
        name: {
            "total_mse": float(np.sum(dw * np.asarray(v["total_mse"]))),
            "div_kinematics_term": float(np.sum(dw * np.asarray(v["div_term"]))),
            "known_division_rate_term": float(
                np.sum(dw * np.asarray(v["known_div_mse"]))
            ),
            "bias_cancellation_cross_term": float(
                np.sum(dw * np.asarray(v["cross_term"]))
            ),
            "max_identity_gap": float(max(v["identity_gap"])),
        }
        for name, v in decomp.items()
    }

    return {
        "division_kinematics": {
            "models": kinematics,
            "hayflick_reduction_vs_linear_pct": float(
                pct_gain(
                    kinematics["sturm_linear_division"]["donor_div_mse"],
                    kinematics["hayflick_gated"]["donor_div_mse"],
                )
            ),
            "age_hayflick_reduction_vs_linear_pct": float(
                pct_gain(
                    kinematics["sturm_linear_division"]["donor_div_mse"],
                    kinematics["age_hayflick_gated"]["donor_div_mse"],
                )
            ),
            "donors_improved_hayflick_vs_linear": hay_vs_lin_wins,
            "donors_improved_age_vs_fixed_hayflick": age_vs_hay_wins,
        },
        "three_term_log_tl_decomposition": terms,
        "anchor_and_shrinkage": {
            "mean_denoised_anchor_upward_shift_log_kb": float(
                np.sum(dw * np.asarray(anchor_shifts))
            ),
            "tau_pdl": TAU_PDL,
            "single_anchor_age_hayflick_mse": float(
                np.sum(dw * np.asarray(single_age_mse))
            ),
            "empirical_bayes_hayflick_mse": float(np.sum(dw * np.asarray(eb_hay_mse))),
            "empirical_bayes_age_hayflick_mse": float(
                np.sum(dw * np.asarray(eb_age_mse))
            ),
        },
    }


def czech_slowdown_test(czech):
    x = np.array([math.log(c["pdt_p7"] / c["pdt_p2"]) for c in czech], float)
    y = np.array([math.log(c["ts_p7"] / c["ts_p2"]) for c in czech], float)
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    r_obs = float((xc @ yc) / math.sqrt(float((xc @ xc) * (yc @ yc))))
    rng = np.random.default_rng(6412)
    draws = 10000
    exceed = 0
    for _ in range(draws):
        yp = rng.permutation(yc)
        rp = float((xc @ yp) / math.sqrt(float((xc @ xc) * (yp @ yp))))
        if abs(rp) >= abs(r_obs) - 1e-12:
            exceed += 1
    slow_short = [y[i] for i in range(len(czech)) if czech[i]["pdt_p7"] >= 50.0]
    fast_short = [y[i] for i in range(len(czech)) if czech[i]["pdt_p7"] < 50.0]
    return {
        "n_lineages": len(czech),
        "pearson_r_log_pdt_ratio_vs_log_ts_change": r_obs,
        "two_sided_permutation_p": float((exceed + 1) / (draws + 1)),
        "mean_log_ts_change_pdt_ge_50h": float(np.mean(slow_short)),
        "mean_log_ts_change_pdt_lt_50h": float(np.mean(fast_short)),
    }


def build(folder, download=False):
    if sha256((HERE / "CANCELLATION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("CANCELLATION.md digest mismatch")
    sturm, korea, czech = read(folder, download)
    lines = sorted({t["line"] for t in sturm})
    frozen = m.HayflickParams.fit(sturm)
    age_ceil = fit_age_ceiling(sturm)

    usa_div = score_usa_divisions_and_eb(sturm)
    kor_dec = score_korea_decomposition(korea, frozen, age_ceil)

    # Paired two-study donor bootstrap for Korean division-kinematics gain (seed 6411)
    rng = np.random.default_rng(6411)
    n_kor = len(korea)
    hay_div_gains, age_div_gains = [], []
    for _ in range(5000):
        c_st = np.bincount(
            rng.integers(len(lines), size=len(lines)), minlength=len(lines)
        )
        if (
            np.count_nonzero(c_st[[i for i, ln in enumerate(lines) if ln != "HEK293"]])
            < 2
        ):
            continue
        lw = {ln: float(c_st[i]) for i, ln in enumerate(lines)}
        p_b = m.HayflickParams.fit(sturm, lw)
        ac_b = fit_age_ceiling(sturm, lw)
        dw_b = np.bincount(rng.integers(n_kor, size=n_kor), minlength=n_kor).astype(
            float
        )
        sub = score_korea_decomposition(korea, p_b, ac_b, donor_weights=dw_b)
        hay_div_gains.append(
            sub["division_kinematics"]["hayflick_reduction_vs_linear_pct"]
        )
        age_div_gains.append(
            sub["division_kinematics"]["age_hayflick_reduction_vs_linear_pct"]
        )

    kor_dec["division_kinematics"]["bootstrap"] = {
        "draws": 5000,
        "valid": len(hay_div_gains),
        "hayflick_vs_linear_interval": [
            float(v) for v in np.percentile(hay_div_gains, [2.5, 97.5])
        ],
        "age_hayflick_vs_linear_interval": [
            float(v) for v in np.percentile(age_div_gains, [2.5, 97.5])
        ],
    }

    return {
        "plan": PLAN,
        "sturm_age_ceiling_fit": {
            "intercept_pdl": age_ceil[0],
            "slope_pdl_per_year": age_ceil[1],
        },
        "empirical_per_division_rates": empirical_rates(sturm, korea, czech),
        "usa_division_kinematics": usa_div,
        "korea_audit": kor_dec,
        "czech_mitotic_slowdown": czech_slowdown_test(czech),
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
        (HERE / "cancellation.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
