"""Anchored post-flight offset comparisons and exact hindsight bounds."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_flight as m

from .evaluate import HERE, omission_summary, pct_gain, visit_subset
from .sources import TIMES, read

PLAN = "53e29a0f4f84ce5b43e4a0c61613f0b422ba1a541c7c233664414bc0954872c4"


def offset_panel(fish_early, act_early, target_raw, penalty=0.25):
    x = m.design(np.column_stack([fish_early, act_early]))
    d = np.log(target_raw) - x[:, 0]
    preds = {
        "zero_offset": np.zeros_like(d),
        "mean_offset": m.predict(x[:, :0], d, penalty=penalty)[0],
        "change_offset": m.predict(x[:, 1:2], d, penalty=penalty)[0],
        "activity_offset": m.predict(x[:, 2:3], d, penalty=penalty)[0],
        "linked_offset": m.predict(x[:, 1:3], d, penalty=penalty)[0],
    }
    errors = {}
    for name, pred in preds.items():
        err = pred - d
        mse = float(np.mean(err**2))
        errors[name] = {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(np.mean(np.abs(err))),
        }
    return {
        "n": len(d),
        "mean_shift": float(np.mean(d)),
        "errors": errors,
        "activity_vs_mean": float(
            pct_gain(errors["mean_offset"]["mse"], errors["activity_offset"]["mse"])
        ),
        "activity_vs_zero": float(
            pct_gain(errors["zero_offset"]["mse"], errors["activity_offset"]["mse"])
        ),
        "linked_vs_change": float(
            pct_gain(errors["change_offset"]["mse"], errors["linked_offset"]["mse"])
        ),
        "linked_vs_zero": float(
            pct_gain(errors["zero_offset"]["mse"], errors["linked_offset"]["mse"])
        ),
    }


def hindsight_bound(fish_early, act_early, target_raw):
    x = m.design(np.column_stack([fish_early, act_early]))
    d = np.log(target_raw) - x[:, 0]
    z = m.standard(x[:, 2:3]).ravel()
    base_mse = float(np.mean(d**2))
    var_d = float(np.var(d))
    beta_star = float(np.mean(d * z))
    corr = float(beta_star / np.sqrt(var_d)) if var_d > 0 else 0.0
    roots = sorted([0.0, 2.0 * beta_star])
    unshifted_best_mse = float(base_mse - beta_star**2)
    centered_best_mse = float(var_d - beta_star**2)
    return {
        "n": len(d),
        "zero_offset_mse": base_mse,
        "centered_constant_mse": var_d,
        "correlation": corr,
        "optimal_beta": beta_star,
        "unshifted_roots": [float(roots[0]), float(roots[1])],
        "unshifted_best_mse": unshifted_best_mse,
        "unshifted_max_gain_vs_zero": float(pct_gain(base_mse, unshifted_best_mse)),
        "centered_best_mse": centered_best_mse,
        "centered_max_gain_vs_zero": float(pct_gain(base_mse, centered_best_mse)),
        "centered_max_gain_vs_constant": float(100.0 * corr**2),
    }


def unshifted_ratio(bound, beta):
    mse = bound["zero_offset_mse"] - 2.0 * beta * bound["optimal_beta"] + beta**2
    return mse / bound["zero_offset_mse"]


def build(folder, download=False):
    if sha256((HERE / "OFFSET.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Offset plan changed")
    fish, act, _ = read(folder, download)
    f_early, a_early, target = visit_subset(fish, act, 5)
    x = m.design(np.column_stack([f_early, a_early]))
    d = np.log(target) - x[:, 0]

    visits = {
        TIMES[idx]: offset_panel(*visit_subset(fish, act, idx)) for idx in (3, 4, 5, 6)
    }
    a_swap = a_early[[*range(9), 10, 9]]
    numbering = {
        "published": visits["R+180"],
        "swapped": offset_panel(f_early, a_swap, target),
        "omit_final_two": offset_panel(f_early[:9], a_early[:9], target[:9]),
    }

    single_vs_change = []
    single_vs_zero = []
    single_act_vs_zero = []
    for i in range(len(d)):
        sub = offset_panel(
            np.delete(f_early, i, axis=0),
            np.delete(a_early, i, axis=0),
            np.delete(target, i),
        )
        single_vs_change.append(sub["linked_vs_change"])
        single_vs_zero.append(sub["linked_vs_zero"])
        single_act_vs_zero.append(sub["activity_vs_zero"])

    rng = np.random.default_rng(6203)
    n = len(d)
    raw_w = np.array(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(5000)],
        dtype=float,
    )
    valid_w = raw_w[np.count_nonzero(raw_w, axis=1) >= 4]
    b_mean = m.predict(x[:, :0], d, weights=valid_w)
    b_chg = m.predict(x[:, 1:2], d, weights=valid_w)
    b_act = m.predict(x[:, 2:3], d, weights=valid_w)
    b_lnk = m.predict(x[:, 1:3], d, weights=valid_w)
    loss = lambda pred: np.sum(valid_w * (pred - d) ** 2, axis=1)
    z_loss = np.sum(valid_w * d**2, axis=1)

    bounds = {
        "published": hindsight_bound(f_early, a_early, target),
        "swapped": hindsight_bound(f_early, a_swap, target),
        "omit_final_two": hindsight_bound(f_early[:9], a_early[:9], target[:9]),
    }

    return {
        "plan": PLAN,
        "visits": visits,
        "numbering": numbering,
        "omissions": {
            "linked_vs_change": omission_summary(single_vs_change),
            "linked_vs_zero": omission_summary(single_vs_zero),
            "activity_vs_zero": omission_summary(single_act_vs_zero),
        },
        "bootstrap": {
            "draws": 5000,
            "valid": len(valid_w),
            "ignored_under_four": int(5000 - len(valid_w)),
            "activity_vs_mean_interval": [
                float(v)
                for v in np.percentile(pct_gain(loss(b_mean), loss(b_act)), [2.5, 97.5])
            ],
            "activity_vs_zero_interval": [
                float(v)
                for v in np.percentile(pct_gain(z_loss, loss(b_act)), [2.5, 97.5])
            ],
            "linked_vs_change_interval": [
                float(v)
                for v in np.percentile(pct_gain(loss(b_chg), loss(b_lnk)), [2.5, 97.5])
            ],
            "linked_vs_zero_interval": [
                float(v)
                for v in np.percentile(pct_gain(z_loss, loss(b_lnk)), [2.5, 97.5])
            ],
        },
        "hindsight": bounds,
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
        (HERE / "offset.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
