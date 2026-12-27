"""Post-score conditional diagnostic. The extra measurement requires follow-up."""

import numpy as np

from biotwinbench.simulators.telomere_turnover import (
    compare,
    inference,
    projection,
    rmse,
)


def diagnostic(data, groups, seed):
    y = data[:, 2:3]
    peer = data[:, 3:4] - data[:, 1:2]

    def errors(w):
        inputs = data[:, :2]
        r = np.eye(len(y)) - projection(inputs, groups, w, 1.0)
        learned = np.eye(len(y)) - projection(
            np.column_stack([inputs, peer]), groups, w, 1.0
        )
        return {
            "both": rmse(r @ y, w),
            "unit": rmse(r @ (y - peer), w),
            "learned": rmse(learned @ y, w),
            "own": rmse(y - projection(inputs[:, :1], groups, w, 1.0) @ y, w),
            "repeat": rmse(y - inputs[:, :1], w),
        }

    keys = [(a, "both") for a in ["unit", "learned"]] + [
        ("unit", "learned"),
        ("both", "own"),
    ]
    scores = errors(np.ones((1, len(data))))
    return {
        "rmse": {k: v.item() for k, v in scores.items()},
        "gain_pct": {k: v.item() for k, v in compare(scores, keys).items()},
        "inference_pct": inference(groups, errors, keys, seed),
    }
