"""Build the standalone research comparison using only reported aggregate values."""

import json
import sys

from .sources import HERE


def pct(x):
    return f"{x:.2f}%".replace("-", "−")


def panel(value, text, rows, foot):
    bars = ""
    for title, x in rows:
        if abs(x) > 2.5:
            raise ValueError("Axis range")
        cls = "bad" if x < 0 else ""
        bars += f'<div><div class="metric"><span>{title}</span><b>{pct(x)}</b></div><div class="rail"><i class="{cls}" style="width:{abs(x) * 20:.3f}%;left:{50 + min(x, 0) * 20:.3f}%"></i></div></div>'
    cls = "bad" if value < 0 else ""
    return f'<article class="{cls}"><div class="score"><strong>{pct(value)}</strong><p>{text}</p></div><div class="plot chance">{bars}</div><p class="output">{foot}</p></article>'


def render():
    r, c, a = [
        json.loads((HERE / (name + ".json")).read_text())
        for name in ("results", "ceiling", "audit")
    ]
    p = r["main"]["vs_base"]
    v, lo, hi = p["joint"]
    t = c["interaction"]
    best = max(t["best"], c["add"]["best"])
    limits = {
        k: max(a[w]["gains"][k] for w in ("interaction", "add"))
        for k in ("1", "5", "24", "47")
    }
    page1 = panel(
        v,
        f"The combined stress model increased squared error slightly. The 95% range for the gain was {pct(lo)} to {pct(hi)}.",
        [
            (label, p[key][0])
            for label, key in (
                ("Combined stress", "joint"),
                ("Urine index", "oxidation"),
                ("Stool index", "gut"),
                ("Seven separate markers", "markers"),
            )
        ],
        "The center mark is zero. Bars to the left mean worse predictions. The model gave stress zero weight in four of five fits.",
    )
    page2 = panel(
        best,
        "With the answers visible, even the best curve in this search removed only a small part of the baseline error.",
        [
            ("Equal weights, held out", t["held_out"][0]),
            ("Equal weights, answers visible", t["grid"][10]),
            ("Best blend, answers visible", best),
        ],
        "The same baseline predictions appear in every comparison. Only the first bar forecasts children whose answers were hidden from the curve.",
    )
    page3 = panel(
        limits["24"],
        "What if the curve had to give the same correction to the top 5% and another common correction to the bottom 5%?",
        [
            (title, limits[k])
            for title, k in (
                ("No grouping", "1"),
                ("Group outer 1%", "5"),
                ("Group outer 5%", "24"),
                ("Group outer 10%", "47"),
            )
        ],
        "These are upper limits with the answers visible. Only the groups at the two extremes change. The middle can still have any decreasing shape.",
    )
    page4 = panel(
        r["transfer"]["vs_base"]["joint"][0],
        "Train in the control arm. Predict the combined intervention arm in other trial blocks. Reverse the direction as a second test.",
        [
            (name, r[k]["vs_base"]["joint"][0])
            for name, k in (
                ("Control to combined", "transfer"),
                ("Combined to control", "reverse"),
                ("Second block split", "alternative"),
                ("Extra urine controls", "urine"),
            )
        ],
        "Both transfer ranges include zero. The arms belong to the same trial, and the children also appear in the first test.",
    )
    text = (HERE / "template.html").read_text()
    for k, v in {
        "panels": page1 + page2 + page3 + page4,
        "grid": json.dumps(t["grid"]),
        "balanced": pct(t["grid"][10]),
        "best": pct(best),
        "robust": pct(limits["24"]),
    }.items():
        text = text.replace("@" + k + "@", v)
    return text


if __name__ == "__main__":
    path = HERE / "demo.html"
    if "--write" in sys.argv:
        path.write_text(render())
    if path.read_text() != render():
        raise ValueError("Demo mismatch")
