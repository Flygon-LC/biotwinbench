"""Evaluate pre-flight telomerase activity forecasts on held-out people only."""

import argparse
import itertools
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_flight as m

from .sources import TIMES, read

HERE = Path(__file__).resolve().parent
PLAN = "9cde535c0e87252bd50e3c9e613c0b3396b04022b6c50eff2aea6bc160b64dcd"
PENALTIES = (0.01, 0.1, 0.25, 1.0, 4.0)
SIMPLE = (
    "repeat_last",
    "repeat_average",
    "followup_mean",
    "ols_mean",
    "ols_separate",
)


def pct_gain(ref_loss, model_loss):
    if np.any(ref_loss <= 0):
        raise ValueError("Zero reference error")
    return 100.0 * (1.0 - model_loss / ref_loss)


def panel_scores(fish_early, act_early, target_raw, penalty=0.25):
    x = m.design(np.column_stack([fish_early, act_early]))
    y = np.log(target_raw)
    early_logs = np.log(fish_early)
    preds = {
        "history": m.predict(x[:, :2], y, penalty=penalty)[0],
        "linked": m.predict(x[:, :3], y, penalty=penalty)[0],
        "activity_change": m.predict(x[:, :4], y, penalty=penalty)[0],
        "ridge_mean": m.predict(x[:, :1], y, penalty=penalty)[0],
        "repeat_last": early_logs[:, 1],
        "repeat_average": x[:, 0],
        "followup_mean": m.predict(x[:, :0], y, penalty=penalty)[0],
        "ols_mean": m.predict(x[:, :1], y, penalty=0.0)[0],
        "ols_separate": m.predict(early_logs, y, penalty=0.0)[0],
    }
    errors = {}
    for name, pred in preds.items():
        diff = pred - y
        mse = float(np.mean(diff**2))
        errors[name] = {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(np.mean(np.abs(diff))),
        }
    best_simple_mse = min(errors[k]["mse"] for k in SIMPLE)
    best_simple_mae = min(errors[k]["mae"] for k in SIMPLE)
    linked_mse = errors["linked"]["mse"]
    return {
        "n": len(y),
        "errors": errors,
        "gain": float(m.compare(x, y, penalty=penalty)[0]),
        "gain_vs_ridge_mean": float(pct_gain(errors["ridge_mean"]["mse"], linked_mse)),
        "gain_vs_best_simple": float(pct_gain(best_simple_mse, linked_mse)),
        "secondary_gain": float(
            pct_gain(errors["history"]["mse"], errors["activity_change"]["mse"])
        ),
        "secondary_vs_linked": float(
            pct_gain(linked_mse, errors["activity_change"]["mse"])
        ),
        "improved": int(
            np.sum(np.abs(preds["linked"] - y) < np.abs(preds["history"] - y))
        ),
        "beats_mse": bool(linked_mse < min(errors["history"]["mse"], best_simple_mse)),
        "beats_mae": bool(
            errors["linked"]["mae"] < min(errors["history"]["mae"], best_simple_mae)
        ),
    }


def omission_summary(values):
    arr = np.asarray(values, float)
    return {
        "count": len(arr),
        "positive": int(np.sum(arr > 0)),
        "range": [float(arr.min()), float(arr.max())],
        "median": float(np.median(arr)),
    }


def visit_subset(fish, act, visit_index):
    early_ok = (
        np.isfinite(fish[:, 1:3]).all(axis=1)
        & (fish[:, 1:3] > 0).all(axis=1)
        & np.isfinite(act[:, 1:3]).all(axis=1)
        & (act[:, 1:3] > 0).all(axis=1)
    )
    later_ok = np.isfinite(fish[:, visit_index]) & (fish[:, visit_index] > 0)
    mask = early_ok & later_ok
    return fish[mask, 1:3], act[mask, 1:3], fish[mask, visit_index]


def transfer_direction(source, destination):
    def score_one(src, dst):
        preds = m.transfer(src, dst[:, :2])
        diff = preds - dst[:, 2:3]
        mse = np.mean(diff**2, axis=0)
        mae = np.mean(np.abs(diff), axis=0)
        return (
            mse,
            mae,
            float(pct_gain(mse[1], mse[2])),
            float(pct_gain(mse[0], mse[2])),
        )

    mse, mae, gain_reduced, gain_repeat = score_one(source, destination)
    src_omit = [
        score_one(np.delete(source, i, axis=0), destination) for i in range(len(source))
    ]
    dst_omit = [
        score_one(source, np.delete(destination, j, axis=0))
        for j in range(len(destination))
    ]
    return {
        "source_n": len(source),
        "destination_n": len(destination),
        "mse": {
            "repeat_baseline": float(mse[0]),
            "length_rank": float(mse[1]),
            "length_and_activity_rank": float(mse[2]),
        },
        "mae": {
            "repeat_baseline": float(mae[0]),
            "length_rank": float(mae[1]),
            "length_and_activity_rank": float(mae[2]),
        },
        "gain_vs_reduced": gain_reduced,
        "gain_vs_repeat": gain_repeat,
        "source_omission_vs_reduced": omission_summary([r[2] for r in src_omit]),
        "source_omission_vs_repeat": omission_summary([r[3] for r in src_omit]),
        "destination_omission_vs_reduced": omission_summary([r[2] for r in dst_omit]),
        "destination_omission_vs_repeat": omission_summary([r[3] for r in dst_omit]),
        "passes": bool(
            gain_reduced > 0
            and gain_repeat > 0
            and min(r[2] for r in src_omit) > 0
            and min(r[3] for r in src_omit) > 0
            and min(r[2] for r in dst_omit) > 0
            and min(r[3] for r in dst_omit) > 0
        ),
    }


def build(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    fish, act, remes = read(folder, download)
    f_early, a_early, target = visit_subset(fish, act, 5)
    if len(target) != 11:
        raise ValueError("Expected 11 complete R+180 histories")
    x = m.design(np.column_stack([f_early, a_early]))
    y = np.log(target)

    primary = panel_scores(f_early, a_early, target)
    swapped = panel_scores(f_early, a_early[[*range(9), 10, 9]], target)
    omit_two = panel_scores(f_early[:9], a_early[:9], target[:9])

    penalties = {}
    for p in PENALTIES:
        h = m.predict(x[:, :2], y, penalty=p)[0]
        lnk = m.predict(x[:, :3], y, penalty=p)[0]
        penalties[str(p)] = {
            "history_mse": float(np.mean((h - y) ** 2)),
            "linked_mse": float(np.mean((lnk - y) ** 2)),
            "gain": float(m.compare(x, y, penalty=p)[0]),
        }

    other_visits = {
        TIMES[idx]: panel_scores(*visit_subset(fish, act, idx)) for idx in (3, 4, 6)
    }

    single_drops = [
        float(m.compare(np.delete(x, i, axis=0), np.delete(y, i))[0])
        for i in range(len(y))
    ]
    double_drops = [
        float(m.compare(np.delete(x, [i, j], axis=0), np.delete(y, [i, j]))[0])
        for i, j in itertools.combinations(range(len(y)), 2)
    ]

    rng_boot = np.random.default_rng(6201)
    n = len(y)
    raw_weights = np.array(
        [np.bincount(rng_boot.integers(n, size=n), minlength=n) for _ in range(5000)],
        dtype=float,
    )
    valid_mask = np.count_nonzero(raw_weights, axis=1) >= 4
    ignored = int(np.sum(~valid_mask))
    valid_w = raw_weights[valid_mask]
    boot_gains = m.compare(x, y, weights=valid_w)
    boot_base = m.predict(x[:, :2], y, weights=valid_w)
    boot_link = m.predict(x[:, :3], y, weights=valid_w)
    boot_sec = m.predict(x[:, :4], y, weights=valid_w)
    boot_rmean = m.predict(x[:, :1], y, weights=valid_w)
    w_loss = lambda pred: np.sum(valid_w * (pred - y) ** 2, axis=1)
    boot_vs_rmean = pct_gain(w_loss(boot_rmean), w_loss(boot_link))
    boot_vs_avg = pct_gain(w_loss(x[None, :, 0]), w_loss(boot_link))
    boot_sec_gain = pct_gain(w_loss(boot_base), w_loss(boot_sec))
    if not np.allclose(boot_gains, pct_gain(w_loss(boot_base), w_loss(boot_link))):
        raise ValueError("Bootstrap gain discrepancy")

    rng_perm = np.random.default_rng(6202)
    shuffled = []
    for _ in range(1999):
        perm = rng_perm.permutation(n)
        x_perm = np.column_stack([x[:, :2], x[perm, 2:4]])
        shuffled.append(float(m.compare(x_perm, y)[0]))
    shuf_arr = np.asarray(shuffled)
    perm_tail = float((1 + np.sum(shuf_arr >= primary["gain"])) / 2000)

    flight_transfer = np.column_stack(
        [
            np.sqrt(f_early[:, 0] * f_early[:, 1]),
            np.sqrt(a_early[:, 0] * a_early[:, 1]),
            target,
        ]
    )
    t_to_remes = transfer_direction(flight_transfer, remes)
    t_to_flight = transfer_direction(remes, flight_transfer)

    interval = np.percentile(boot_gains, [2.5, 97.5]).tolist()
    passes = bool(
        primary["beats_mse"]
        and primary["beats_mae"]
        and interval[0] > 0
        and min(single_drops) > 0
        and swapped["gain"] > 0
        and omit_two["gain"] > 0
        and perm_tail < 0.05
    )

    return {
        "plan": PLAN,
        "primary": primary,
        "numbering": {
            "published": primary,
            "swapped": swapped,
            "omit_final_two": omit_two,
        },
        "penalties": penalties,
        "visits": other_visits,
        "omissions": {
            "single": omission_summary(single_drops),
            "double": omission_summary(double_drops),
        },
        "bootstrap": {
            "draws": 5000,
            "valid": len(valid_w),
            "ignored_under_four": ignored,
            "interval": [float(v) for v in interval],
            "vs_ridge_mean_interval": [
                float(v) for v in np.percentile(boot_vs_rmean, [2.5, 97.5])
            ],
            "vs_repeat_average_interval": [
                float(v) for v in np.percentile(boot_vs_avg, [2.5, 97.5])
            ],
            "secondary_interval": [
                float(v) for v in np.percentile(boot_sec_gain, [2.5, 97.5])
            ],
        },
        "permutation": {
            "shuffles": 1999,
            "tail": perm_tail,
            "range": [float(v) for v in np.percentile(shuf_arr, [2.5, 97.5])],
        },
        "transfer": {
            "flight_to_lymphoma": t_to_remes,
            "lymphoma_to_flight": t_to_flight,
            "passes": bool(t_to_remes["passes"] and t_to_flight["passes"]),
        },
        "passes": passes,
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
