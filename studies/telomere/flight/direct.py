"""Independent augmented least-squares solver checking every headline score."""

import math

import numpy as np

from .sources import TIMES


def augmented_loo(features, target, penalty):
    """Leave-one-out ridge or OLS via augmented least squares per held-out row."""
    x = np.asarray(features, float)
    y = np.asarray(target, float)
    n, p = x.shape
    preds = np.empty(n, float)
    for i in range(n):
        xt = np.delete(x, i, axis=0)
        yt = np.delete(y, i)
        my = float(np.mean(yt))
        if p == 0:
            preds[i] = my
            continue
        mx = np.mean(xt, axis=0)
        sx = np.sqrt(np.mean((xt - mx) ** 2, axis=0))
        sx = np.where(sx < 1e-12, 1.0, sx)
        zt = (xt - mx) / sx
        zi = (x[i] - mx) / sx
        if penalty > 0:
            scale = math.sqrt((n - 1) * penalty)
            a_mat = np.vstack([zt, scale * np.eye(p)])
            b_vec = np.concatenate([yt - my, np.zeros(p)])
        else:
            a_mat = zt
            b_vec = yt - my
        coef, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
        preds[i] = my + float(zi @ coef)
    return preds


def midranks_1d(values):
    v = np.asarray(values, float)
    n = len(v)
    out = np.empty(n, float)
    for i in range(n):
        less = np.sum(v < v[i])
        equal = np.sum(v == v[i])
        out[i] = (less + 0.5 * equal) / n
    return out


def direct_transfer(source, destination):
    s = np.asarray(source, float)
    d = np.asarray(destination, float)
    n = len(s)

    def std_cols(cols):
        r = np.column_stack([midranks_1d(cols[:, j]) for j in range(cols.shape[1])])
        return (r - np.mean(r, axis=0)) / np.std(r, axis=0)

    a = std_cols(s[:, :2])
    b = std_cols(d[:, :2])
    y = (s[:, 2] - np.mean(s[:, 0])) / np.std(s[:, 0])
    ym = float(np.mean(y))
    dm = float(np.mean(d[:, 0]))
    ds = float(np.std(d[:, 0]))
    cols = [d[:, 0].copy()]
    for p in (1, 2):
        scale = math.sqrt(n * 0.25)
        mat = np.vstack([a[:, :p], scale * np.eye(p)])
        rhs = np.concatenate([y - ym, np.zeros(p)])
        coef, *_ = np.linalg.lstsq(mat, rhs, rcond=None)
        cols.append(dm + ds * (ym + b[:, :p] @ coef))
    return np.column_stack(cols)


def features(fish_early, act_early):
    lf = np.log(fish_early)
    la = np.log(act_early)
    return np.column_stack(
        [
            0.5 * (lf[:, 0] + lf[:, 1]),
            lf[:, 1] - lf[:, 0],
            0.5 * (la[:, 0] + la[:, 1]),
            la[:, 1] - la[:, 0],
        ]
    )


def check(raw_tables, results_doc, offset_doc):
    fish, act, remes = raw_tables
    diffs = []

    def record(a, b):
        diffs.append(abs(float(a) - float(b)))

    # Check primary, numbering, and other visits
    cases = [
        ("published", fish[:, 1:3], act[:, 1:3], fish[:, 5], results_doc["primary"]),
        (
            "swapped",
            fish[:, 1:3],
            act[[*range(9), 10, 9], 1:3],
            fish[:, 5],
            results_doc["numbering"]["swapped"],
        ),
        (
            "omit_final_two",
            fish[:9, 1:3],
            act[:9, 1:3],
            fish[:9, 5],
            results_doc["numbering"]["omit_final_two"],
        ),
    ]
    for idx in (3, 4, 6):
        mask = np.isfinite(fish[:, idx]) & (fish[:, idx] > 0)
        cases.append(
            (
                TIMES[idx],
                fish[mask, 1:3],
                act[mask, 1:3],
                fish[mask, idx],
                results_doc["visits"][TIMES[idx]],
            )
        )

    for _, fe, ae, yt_raw, saved in cases:
        x = features(fe, ae)
        y = np.log(yt_raw)
        direct_preds = {
            "history": augmented_loo(x[:, :2], y, 0.25),
            "linked": augmented_loo(x[:, :3], y, 0.25),
            "activity_change": augmented_loo(x[:, :4], y, 0.25),
            "ridge_mean": augmented_loo(x[:, :1], y, 0.25),
            "repeat_last": np.log(fe[:, 1]),
            "repeat_average": x[:, 0],
            "followup_mean": augmented_loo(x[:, :0], y, 0.25),
            "ols_mean": augmented_loo(x[:, :1], y, 0.0),
            "ols_separate": augmented_loo(np.log(fe), y, 0.0),
        }
        for name, pred in direct_preds.items():
            mse = float(np.mean((pred - y) ** 2))
            record(mse, saved["errors"][name]["mse"])
        gain = 100.0 * (
            1.0
            - np.mean((direct_preds["linked"] - y) ** 2)
            / np.mean((direct_preds["history"] - y) ** 2)
        )
        record(gain, saved["gain"])

    # Penalty grid
    x11 = features(fish[:, 1:3], act[:, 1:3])
    y11 = np.log(fish[:, 5])
    for p_str, saved_p in results_doc["penalties"].items():
        p = float(p_str)
        h = augmented_loo(x11[:, :2], y11, p)
        lnk = augmented_loo(x11[:, :3], y11, p)
        hmse = float(np.mean((h - y11) ** 2))
        lmse = float(np.mean((lnk - y11) ** 2))
        record(hmse, saved_p["history_mse"])
        record(lmse, saved_p["linked_mse"])
        record(100.0 * (1.0 - lmse / hmse), saved_p["gain"])

    # Transfer checks
    flight_tr = np.column_stack(
        [
            np.sqrt(fish[:, 1] * fish[:, 2]),
            np.sqrt(act[:, 1] * act[:, 2]),
            fish[:, 5],
        ]
    )
    for key, src, dst in [
        ("flight_to_lymphoma", flight_tr, remes),
        ("lymphoma_to_flight", remes, flight_tr),
    ]:
        preds = direct_transfer(src, dst)
        mses = np.mean((preds - dst[:, 2:3]) ** 2, axis=0)
        saved_tr = results_doc["transfer"][key]
        record(mses[0], saved_tr["mse"]["repeat_baseline"])
        record(mses[1], saved_tr["mse"]["length_rank"])
        record(mses[2], saved_tr["mse"]["length_and_activity_rank"])
        record(100.0 * (1.0 - mses[2] / mses[1]), saved_tr["gain_vs_reduced"])
        record(100.0 * (1.0 - mses[2] / mses[0]), saved_tr["gain_vs_repeat"])

    # Anchored offset and hindsight checks
    for idx in (3, 4, 5, 6):
        mask = np.isfinite(fish[:, idx]) & (fish[:, idx] > 0)
        x = features(fish[mask, 1:3], act[mask, 1:3])
        d = np.log(fish[mask, idx]) - x[:, 0]
        saved_off = offset_doc["visits"][TIMES[idx]]
        for name, cols in [
            ("mean_offset", x[:, :0]),
            ("change_offset", x[:, 1:2]),
            ("activity_offset", x[:, 2:3]),
            ("linked_offset", x[:, 1:3]),
        ]:
            pred = augmented_loo(cols, d, 0.25)
            record(np.mean((pred - d) ** 2), saved_off["errors"][name]["mse"])

    d11 = y11 - x11[:, 0]
    z11 = (x11[:, 2] - np.mean(x11[:, 2])) / np.std(x11[:, 2])
    best_unshifted = float(
        np.min([np.mean((d11 - b * z11) ** 2) for b in [float(np.mean(d11 * z11))]])
    )
    record(best_unshifted, offset_doc["hindsight"]["published"]["unshifted_best_mse"])

    max_diff = max(diffs)
    if max_diff > 1e-9:
        raise ValueError(f"Direct verification mismatch: {max_diff}")
    return len(diffs), max_diff
