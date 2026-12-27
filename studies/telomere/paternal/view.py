"""Render the offline comparison from aggregates only."""

import json

from .sources import HERE


def fmt(v, d=0):
    return f"{v:,.{d}f}".replace("-", "−")


def panel(metric, note, rows, foot, scale, unit=" bp"):
    bars = ""
    for name, low, high in rows:
        ispoint = high is None
        label = fmt(low, 2 if unit == "%" else 0) + unit
        if ispoint:
            low, high = sorted([0, low])
        else:
            label = fmt(low) + " to " + fmt(high)
        if not -scale <= low <= high <= scale:
            raise ValueError("Axis changed")
        bars += f'<div><div class="metric"><span>{name}</span><b>{label}</b></div><div class="rail"><i class="{"bad" if high <= 0 or low < 0 else ""}" style="width:{(high - low) * 50 / scale:.4f}%;left:{50 + low * 50 / scale:.4f}%"></i></div></div>'
    cls = "bad" if metric.startswith("−") else ""
    return f'<article class="{cls}"><div class="score"><strong>{metric}</strong><p>{note}</p></div><div class="plot chance">{bars}</div><p class="output">{foot}</p></article>'


def render():
    a, b, c, d = [
        json.loads((HERE / (k + ".json")).read_text())
        for k in ("results", "bounds", "outside", "audit")
    ]
    r = a["main"]
    p = r["gains"]
    low, high = r["ranges"]["midpoint"]
    first = panel(
        fmt(p["midpoint"], 2) + "%",
        f"Giving the father’s age extra weight raised squared error. The 95% range for error reduction was {fmt(low, 2)}% to {fmt(high, 2)}%.",
        [
            (name, p[k], None)
            for name, k in [
                ("Against average age", "midpoint"),
                ("Against reversed roles", "swap"),
                ("Against a fitted gap", "free"),
            ]
        ],
        "We held out one family at a time. Each comparison used both parents’ blood readings and the child’s age. Negative means worse.",
        4.2,
        "%",
    )
    arm = b["arms"]
    second = panel(
        fmt(arm["all"]["lower"], 1) + " bp",
        "The smallest possible mean difference in favor of paternal copies among children with both measurements, given the published lists.",
        [
            (name, arm[k]["lower"], arm[k]["upper"])
            for name, k in [
                ("Overall", "all"),
                ("Short group", "Short"),
                ("Long group", "Long"),
            ]
        ],
        "Possible mean gaps in base pairs. The published lists omit family links. These bounds cover missing pairings and say nothing about sampling uncertainty.",
        1500,
    )
    age = b["age_bins"]
    third = panel(
        fmt(b["older_minus_younger"]["worst"]["marginal"]) + " bp",
        "The difference grew by this much between the youngest and oldest published groups. Children can appear in different groups for each parent.",
        [
            (label, v["worst"]["lower"], v["worst"]["upper"])
            for label, v in zip(["Under 28", "28 to 33", "Over 33"], age, strict=True)
        ],
        "Possible gaps in bp for children whose parents were both in the indicated age band. Each range includes zero.",
        2100,
    )
    x = c["unique"]["metrics"]
    g = x["gap"]
    fourth = panel(
        fmt(g[0]) + " bp",
        f"Average paternal minus maternal span across 110 family groups. The 95% range ran from {fmt(g[1])} to {fmt(g[2])} bp.",
        [
            ("Family study", arm["all"]["marginal"], None),
            ("Outside assemblies", g[0], None),
            ("Unassigned copies", c["hic"]["metrics"]["gap"][0], None),
        ],
        "The outside study used assembled DNA spans. A similar gap appeared for copies without parent labels. Their order has no parental interpretation.",
        500,
    )
    out = (HERE / "template.html").read_text()
    for key, value in {
        "panels": first + second + third + fourth,
        "mean": g[0],
        "square": x["rmse_zero"][0] ** 2,
        "oracle": fmt(g[0], 1),
        "gain": fmt(x["fixed_vs_zero"][0], 3) + "%",
        "limit": fmt(d["unique"]["oracle_pct"], 3) + "%",
    }.items():
        out = out.replace("@" + key + "@", str(value))
    return out


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
