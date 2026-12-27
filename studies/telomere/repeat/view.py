"""Render the offline comparison from aggregates only."""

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
    from .replay import read

    docs = read()
    cases = docs["results"]["tests"]
    main = cases["main"]
    v = docs["visibility"]
    panels = docs["transfer"]["panels"]["200"]
    avg, lo, hi = main["effects"]["gap"]
    first = panel(
        fmt(avg) + " bp",
        f"The labelled side measured longer in {main['positive_count']} of {main['pairs']} pairs on the second platform. The average gap had a 95% range of {fmt(lo)} to {fmt(hi)} base pairs.",
        [
            (label, main["effects"][k][0], None)
            for label, k in [
                ("Measured gap", "gap"),
                ("Predicted from spacing", "spacing"),
                ("Gap left over", "minus_spacing"),
            ]
        ],
        "We compared two copies of the same chromosome end in each sample. Long stretches can make duplicates easier to spot. Each sample counts equally.",
        1150,
    )
    g = main["gain"]
    n, lo, hi = g["sensor_offset"]
    second = panel(
        fmt(n, 2) + "%",
        f"Adding spacing to our strongest regression reduced squared error by this much. The 95% range runs from {fmt(lo, 2)}% to {fmt(hi, 2)}%.",
        [
            (label, g[k][0], None)
            for label, k in [
                ("Assume equal lengths", "distance"),
                ("Average gap", "mean_offset"),
                ("Read quality proxies", "tech_offset"),
                ("Also use other lengths", "sensor_offset"),
            ]
        ],
        "Each bar compares a model with spacing to its own baseline. We refit on other samples. All four uncertainty ranges include zero.",
        22,
        "%",
    )
    third = panel(
        fmt(cases["blocked"]["gain"]["sensor_offset"][0], 2) + "%",
        "Spacing hurt when we also excluded training samples that shared any tested chromosome. Negative means more squared error.",
        [
            (label, cases[k]["gain"]["sensor_offset"][0], None)
            for label, k in [
                ("All eligible pairs", "main"),
                ("Five reads per copy", "strict"),
                ("Exclude chromosome 19", "exclude19"),
                ("Separate chromosomes", "blocked"),
            ]
        ],
        "Gains over the strongest regression. The five-read check had just 16 samples. Its range also included a loss.",
        38,
        "%",
    )
    fourth = panel(
        fmt(panels["fiber_reads"]["vs_fit"][0], 2) + "%",
        "In a separate test we used similar repeats in other samples to predict which copy spanned more DNA. The Fiber-seq error increased.",
        [
            (label, panels[k]["vs_fit"][0], None)
            for label, k in [
                ("Nanopore group · assembly", "nanopore_assembly"),
                ("Nanopore · reads", "nanopore_reads"),
                ("Fiber group · assembly", "fiber_assembly"),
                ("Fiber-seq · reads", "fiber_reads"),
            ]
        ],
        "Squared error reduction on log span gaps against a refitted regression. We used 200 base pairs to compare repeats. Neither group passed.",
        1.6,
        "%",
    )
    a, _, b = v["median"]["scenarios"]
    out = (HERE / "template.html").read_text()
    for key, value in {
        "panels": first + second + third + fourth,
        "start": a["gain"][0],
        "finish": b["gain"][0],
        "gap": b["gap"][0],
        "gain": fmt(g["distance"][0], 2) + "%",
        "bias": fmt(b["gain"][0], 2) + "%",
    }.items():
        out = out.replace("@" + key + "@", str(value))
    return out


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
