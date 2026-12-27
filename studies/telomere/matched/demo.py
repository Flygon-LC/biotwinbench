"""Render the offline comparison from audited summary scores."""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    check = read("compare")
    third = read("third")
    panels = read("panels")
    points = check["points"]
    n = len(points)
    scores = []
    states = []
    out = max(range(n), key=lambda i: abs(points[i][0] - points[i][1]))
    for k, name in zip([1, 0, -1], ["Keep", "Average", "Swap"], strict=True):
        correct = sum(x * k * y > 0 for x, y, _ in points)
        rmse = math.sqrt(sum((k * x - y) ** 2 for x, y, _ in points) / n)
        poses = [
            f"translate({50 + k * x * 100 / 2.1:.5f}%,{50 - y * 100 / 2.1:.5f}%)"
            for x, y, _ in points
        ]
        states.append(
            {
                "poses": poses,
                "correct": f"{correct}/{n}",
                "error": f"{rmse:.3f}",
                "alt": f"{name}. {correct} of {n} directions correct, log ratio error {rmse:.3f}.",
            }
        )

    def spans(key):
        return "".join(
            "<span" + (' class="shown"' if i == 0 else "") + ">" + v[key] + "</span>"
            for i, v in enumerate(states)
        )

    for key, title in [
        ("schmidt", "Schmidt alone"),
        ("sanchez", "Sanchez alone"),
        ("both", "Average of log ratios"),
    ]:
        scores.append((title, third[key]["correct"], third[key]["rmse"]))
    scores.append(
        (
            "Regression on both",
            sum(y * v > 0 for _, y, v in points),
            check["ridge"]["rmse"],
        )
    )
    t = (HERE / "layout.html").read_text()
    fields = {
        "common": str(panels["paired"]),
        "agree": str(panels["both_correct"]),
        "strict": str(panels["both_robust"]),
        "counts": spans("correct"),
        "errors": spans("error"),
        "alt": states[0]["alt"],
        "dots": "".join(
            '<i class="dot'
            + (" out" if i == out else "")
            + '" style="transform:'
            + pose
            + '"></i>'
            for i, pose in enumerate(states[0]["poses"])
        ),
        "state": json.dumps(states, separators=(",", ":")),
        "scores": "".join(
            f"<tr><td>{title}</td><td>{right}/{n}</td><td>{rmse:.3f}</td></tr>"
            for title, right, rmse in scores
        ),
        "minimum": str(third["both"]["sure_correct"]),
        "expected": f"{math.exp(points[out][0]):.2f}",
        "actual": f"{math.exp(points[out][1]):.2f}",
        "harm": f"{-read('results')['primary']['colon']['matched']['map']['gain']:.1f}",
    }
    for k, v in fields.items():
        t = t.replace("%%" + k + "%%", v)
    return t


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
