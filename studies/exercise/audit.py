"""Independent arithmetic on predictions. Also compare the observed top two after scoring."""

import json
import sys

import numpy as np

from physiology import forecast, load
from replay import entries, read
from round_rules import ROOT


def audit(folder):
    train, _ = load(folder, 1999)
    runs, _ = entries(read("roster.json"), read("sealed.json"))
    weights = {m["id"]: np.asarray(w, float) for m, w in runs}
    board = read("board.json")["ranked"]
    scores = read("sensor.json")
    raw = []
    groups = []
    for idx, y in enumerate((2001, 2003)):
        test, _ = load(folder, y)
        p = forecast(train, test[:2])
        observations = np.concatenate([test[2], test[2]], axis=2).transpose(0, 2, 1)
        loss = (observations - p[..., 0]) ** 2
        block = [loss[..., None]]
        for m in board:
            w = weights[m["id"]]
            blend = np.einsum(
                "nthk,rtk->nthr", p[..., :4], w / w.sum(axis=2, keepdims=True)
            )
            block.append((observations[..., None] - blend) ** 2)
        raw.append(np.concatenate(block, axis=3))
        groups.append(test[3])
        for a in scores[idx].values():
            if (
                isinstance(a, dict)
                and not a["interval"][0] < a["percent"] < a["interval"][1]
            ):
                raise ValueError("Check sensor interval")

    def points(mse):
        return (100 * mse[..., :1] / (mse[..., :1] + mse[..., 1:])).mean((1, 2))

    result = np.mean([points(x.mean(axis=0, keepdims=True)) for x in raw], axis=0)
    archived = np.asarray([m["runs"] for m in board]).ravel()
    np.testing.assert_allclose(result[0], archived, rtol=0, atol=1e-10)
    # Separate draw for the post-selection comparison, without holding stacks of replicate covariance matrices.
    rng = np.random.default_rng(123789)
    both = []
    for x, g in zip(raw, groups, strict=True):
        ids, index = np.unique(g, axis=0, return_inverse=True)
        totals = np.stack(
            [x[index == k, ..., :11].sum(axis=0) for k in range(len(ids))]
        )
        draws = []
        for st in np.unique(ids[:, 0]):
            available = np.where(ids[:, 0] == st)[0]
            draws.append(rng.choice(available, (4000, len(available))))
        sampled = totals[np.concatenate(draws, axis=1)].sum(axis=1)
        both.append(points(sampled))
    per_call = np.mean(both, axis=0).reshape(4000, 2, 5)
    sims = np.take_along_axis(
        per_call, rng.integers(0, 5, size=per_call.shape), axis=2
    ).mean(2)
    return {
        "models": [r["name"] for r in board[:2]],
        "gap": board[0]["overall"] - board[1]["overall"],
        "interval": np.quantile(sims[:, 0] - sims[:, 1], [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    summary = audit(sys.argv[1])
    out = ROOT / "top_two.json"
    if out.exists():
        saved = read(out.name)
        assert saved["models"] == summary["models"]
        np.testing.assert_allclose(saved["interval"], summary["interval"], atol=1e-9)
    else:
        out.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
