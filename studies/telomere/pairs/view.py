"""Build an offline, aggregate-only demo of the assignment sensitivity."""

import json

from .evaluate import HERE


def render():
    v = json.loads((HERE / "results.json").read_text())["cohorts"]
    b = json.loads((HERE / "bounds.json").read_text())
    panels = buttons = ""
    for label, key, cap, note in [
        (
            "Original",
            "main",
            "1",
            "Pair differences up to one standard deviation on three comparison measures.",
        ),
        (
            "Tighter",
            "tight",
            "0.5",
            "Cut the maximum difference on each measure to half a standard deviation.",
        ),
        (
            "Looser",
            "loose",
            "2",
            "Allow differences up to two standard deviations on each measure.",
        ),
        (
            "Balanced",
            "balanced",
            None,
            "Keep the original limits and bring each group average within 0.10 standard deviations.",
        ),
    ]:
        pressed = label == "Original"
        buttons += f'<button aria-pressed="{str(pressed).lower()}">{label}</button>'
        panels += f'<article aria-hidden="{str(not pressed).lower()}"><p class="hint">{note}</p>'
        for name, place in [("uk_present", "UK"), ("spain_present", "Spain")]:
            if cap:
                r = v[name][key]
                lo, hi = (b[name][cap][k][0] for k in ("fewest", "most"))
            else:
                r = b[name][key]
                lo, hi = r["fewest"], r["most"]
            n, w = r["pairs"], r["wins"]
            panels += f"""<div class="chart"><div class="line"><b>{place}</b><strong>{w} of {n} correct</strong></div>
<div class="track" aria-hidden="true"><span style="left:{100 * lo / n}%;width:{100 * (hi - lo) / n}%"></span><i style="left:{100 * w / n}%"></i></div>
<small>Possible correct counts · {lo:g} to {hi:g} of {n}</small></div>"""
        panels += "</article>"
    return (
        (HERE / "template.html")
        .read_text()
        .replace("%%panels%%", panels)
        .replace("%%buttons%%", buttons)
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
