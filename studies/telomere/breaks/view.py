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
    import json

    tests = json.loads((HERE / "results.json").read_text())["tests"]
    audit = json.loads((HERE / "audit.json").read_text())["baseline"]
    a = tests["main"]["baseline"]["all"]
    b = tests["main"]["conditional"]["all"]
    first = panel(
        fmt(a["reduction"][0], 2) + "%",
        "Adding local telomere lengths raised squared error. The 95% range for error reduction was −7.40% to +0.55%.",
        [
            (label, tests[key]["baseline"]["all"]["reduction"][0], None)
            for label, key in [
                ("Main test", "main"),
                ("All autosomes", "all"),
                ("Calls on both arms", "present"),
            ]
        ],
        "Each bar measures improvement over a refitted regression. The middle line marks zero. A bar to the left means more error.",
        6,
        "%",
    )
    second = panel(
        fmt(b["reduction"][0], 2) + "%",
        "We also gave both models the rates on the other chromosomes in the tumor. Adding local length again made the estimates worse.",
        [
            (label, tests[key]["conditional"]["all"]["reduction"][0], None)
            for label, key in [
                ("Main test", "main"),
                ("All autosomes", "all"),
                ("Calls on both arms", "present"),
            ]
        ],
        "The regression and its extension both got to see extra data. Neither saw the event rates for the pair being tested.",
        7,
        "%",
    )
    third = panel(
        str(a["shuffled_at_least_as_good"]) + " / 999",
        "This many random reassignments of lengths to other chromosome positions within each tumor scored at least as well as the correct assignment.",
        [
            (label, 100 * (1 - a["mse"][j] / a["mse"][1]), None)
            for label, j in [("Correct assignment", 2), ("Swapped arms", 3)]
        ],
        "Both comparisons use the first regression as the reference. Even reading the two arms backwards did slightly better than matching them correctly.",
        4,
        "%",
    )
    fourth = panel(
        fmt(audit["five"], 2) + "%",
        "With all the answers visible, this was the most error we could remove by adding a weighted sum of the five length features to fixed baseline predictions.",
        [
            (label, value, None)
            for label, value in [
                ("One length contrast", audit["one"]),
                ("All five terms", audit["five"]),
                ("Shuffled median", audit["random"][1]),
            ]
        ],
        "These fits used the test answers. Shuffled data often did better. The limit applies only to these corrections to this particular baseline.",
        2,
        "%",
    )
    p, q = audit["curve"]
    return (
        (HERE / "template.html")
        .read_text()
        .replace("@panels@", first + second + third + fourth)
        .replace("@p@", str(p))
        .replace("@q@", str(q))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
