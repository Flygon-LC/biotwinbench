"""Exploratory telomere-only replay. Run python -m scripts.telo_forecast."""

from pathlib import Path
from statistics import fmean

from biotwinbench.challenge import aging_passages as archive
from biotwinbench.challenge.passage_program import LINES, inputs, predict
from biotwinbench.challenge.passage_score import controls, score

ROOT = Path(__file__).resolve().parents[1] / "evals" / "aging_passages"
KEY = "telomere"


def control_centers(early, base):
    """Forecast at every passage before selecting any observed test windows."""
    level = {k: inputs(early[k], int(k in "ABC"))[KEY] for k in LINES}
    last = {
        k: max((int(p), row[KEY]) for p, row in early[k].items() if KEY in row)[1]
        for k in LINES
    }
    shared = {}
    pooled = {}
    for k in LINES:
        shared[k] = {}
        pooled[k] = {}
        for p in base[k]:
            changes = {j: base[j][p]["center"][KEY] - level[j] for j in LINES}
            pooled[k][p] = level[k] + fmean(changes.values())
            shared[k][p] = level[k] + fmean(changes[j] for j in LINES if j != k)
    return {
        "pooled": pooled,
        "other_five": shared,
        "last_assay": {k: dict.fromkeys(base[k], last[k]) for k in LINES},
        "flat": {k: dict.fromkeys(base[k], level[k]) for k in LINES},
    }


def summarize(primary):
    cells = [r for r in primary["cells"] if r["feature"] == KEY]
    by_line = {k: [r for r in cells if r["line"] == k] for k in LINES}
    errors = {
        k: fmean(abs(r["observed"] - r["center"]) for r in rows)
        for k, rows in by_line.items()
    }
    losses = {k: fmean(r["loss"] for r in rows) for k, rows in by_line.items()}
    return {
        "windows": len(cells),
        "mae": fmean(errors.values()),
        "wis": primary["by_feature"][KEY],
        "by_line": losses,
        "omit": {k: fmean(losses[j] for j in LINES if j != k) for k in LINES},
    }


def replay():
    """Run every archived entry first, then probe the best telomere score."""
    board, details = archive.replay(ROOT)
    rows = {k: summarize(d["primary"]) for k, d in details.items()}
    best = min(board["entries"], key=lambda r: r["by_feature"][KEY])["id"]
    _, packet = archive.public_inputs(ROOT)
    _, obs = archive.study(ROOT)
    answer = archive.decode((ROOT / "submissions" / f"{best}.json").read_bytes())
    runs, _ = predict(packet, answer)
    base = {k: runs[k]["base"] for k in LINES}
    alternatives = control_centers(packet["early"], base)
    # Only change the predicted center. Keep the chosen entry's original widths.
    for name, centers in alternatives.items():
        pred = controls(packet)["persistence"]
        for k in LINES:
            for p, row in pred[k].items():
                row["center"][KEY] = centers[k][p]
                row["radius"] = base[k][p]["radius"]
        rows[name] = summarize(score(pred, obs["primary"], packet["scales"]))
    return best, rows


if __name__ == "__main__":
    winner, results = replay()
    print(f"Exploratory controls use {winner}'s interval widths. Lower is better.")
    print("method           windows    MAE     WIS    WIS omitting each line A–F")
    for name, row in sorted(results.items(), key=lambda pair: pair[1]["wis"]):
        print(
            f"{name:16} {row['windows']:4}    {row['mae']:.4f}  {row['wis']:.4f}  ",
            " ".join(f"{v:.4f}" for v in row["omit"].values()),
        )
