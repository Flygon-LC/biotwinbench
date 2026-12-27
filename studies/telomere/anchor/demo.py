"""Self-contained research demo generated only from aggregate reports."""

import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).parent


def render():
    def report(name):
        return json.loads((HERE / (name + ".json")).read_text())

    r, p, q, t = map(report, ("results", "pattern", "pairs", "tail"))
    raw = p["raw_rmse"]
    g = p["fixed_gain"]
    between = q["difference_rmse"]

    def pct(x):
        return f"{abs(x):.1f}%"

    def interval(nums):
        return f"{nums[1]:.1f}% to {nums[2]:.1f}%".replace("-", "−")

    def bar(name, v):
        return f'<div class="sample"><span>{name}</span><div class="bar"><span style="width:{100 * v:.3f}%"></span></div><strong>{v:.3f}</strong></div>'

    pages = [
        (
            "Readings",
            pct(g["average"][0]),
            "less squared error",
            "We hid one cell group at a time. Adding a fixed correction for each cell group improved the average result for 19 of 20 people.",
            [("Simple average", raw["average"]), ("Corrected", raw["carrier"])],
            f"95% interval for the reduction in squared error, {interval(g['average'])}.",
        ),
        (
            "Differences",
            "0%",
            "change in squared error",
            "Now predict how far apart two people are. Adding the same amount to both predictions cancels when we subtract them.",
            [("Simple average", between["average"]), ("Corrected", between["carrier"])],
            "All 190 comparisons gave identical errors before and after correction. These comparisons share 20 people.",
        ),
        (
            "Refit",
            pct(g["offset"][0]),
            "more squared error",
            "Return to the hidden readings. A simpler correction learned from the other 19 people worked better than the published carrier pattern.",
            [("Corrected", raw["carrier"]), ("Local correction", raw["offset"])],
            "This comparison lets the local model learn from the receiving study. The published correction had no local fitting.",
        ),
    ]
    buttons = ""
    cases = ""
    for label, value, caption, note, bars, limit in pages:
        buttons += f'<button type="button">{label}</button>'
        cases += f'<article class="case"><div class="figrow"><b>{value}</b><h3>{caption}</h3></div><p>{note}</p>{"".join(bar(*pair) for pair in bars)}<small>{limit}</small></article>'
    pieces = ""
    for key, name in [("average", "Simple average"), ("carrier", "Corrected")]:
        z = q["exact"][key]
        bias, scatter = [float(Fraction(z[m])) for m in ("bias", "scatter")]
        pieces += f'<div class="scale"><span>{name}</span><span>{bias:.3f} + {scatter:.3f}</span></div><div class="sums"><i style="width:{200 * bias:.3f}%"></i><i style="width:{200 * scatter:.3f}%"></i></div>'
    fields = {
        "BUTTONS": buttons,
        "CASES": cases,
        "PARTS": pieces,
        "RANK": r["rank"],
        "PAIR": f"{between['linked']:.3f}",
        "AVG": f"{between['average']:.3f}",
        "CLIN": f"{t['percentile']['rmse']['carrier']:.2f}",
        "FITTED": f"{t['percentile']['rmse']['refit']:.2f}",
    }
    raw = (HERE / "layout.html").read_text()
    for k, v in fields.items():
        raw = raw.replace("@@" + k + "@@", str(v))
    return raw


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
