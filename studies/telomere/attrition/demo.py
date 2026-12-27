"""Render the attrition study without any external resources."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def pct(x):
    return f"{x:.1%}".replace("-", "−")


def render():
    def read(k):
        return json.loads((HERE / (k + ".json")).read_text())

    data = read("shrinkage")["optical"]["center_vs"]
    buttons = []
    cases = []
    for i, (name, title, source, why) in enumerate(
        [
            (
                "Shared",
                "Against constant loss",
                data["shared"],
                "Assume all ends lose the same length. Our model also uses an earlier visit to estimate how much the spread of lengths will change.",
            ),
            (
                "Regression",
                "Against local regression",
                data["linear"],
                "Let a regression learn both average loss and its relationship to starting length from earlier optical measurements. The interval now includes zero.",
            ),
            (
                "Halfway",
                "Against a fixed rule",
                data["0.5"],
                "Move each end halfway toward the average, then subtract the same loss. This simple rule beats our model here. In sequencing, our model won this comparison.",
            ),
        ]
    ):
        buttons.append(f'<button type="button" aria-controls="case{i}">{name}</button>')
        a = source["gain"]
        lo, hi = source["interval"]
        if not -0.5 < lo <= a <= hi < 0.75:
            raise ValueError("Plot range")
        cls = "case" if lo > 0 else "case loss"
        cases.append(f"""<article id="case{i}" class="{cls}">
<div class="figrow"><h3>{title}</h3><b>{pct(a)}</b></div>
<div class="plot" aria-hidden="true"><div class="band" style="left:{(lo + 0.5) / 0.0125}%;width:{(hi - lo) / 0.0125}%"></div><div class="dot" style="left:{(a + 0.5) / 0.0125}%"></div></div>
<div class="axis"><span>−50%</span><span style="left:40%">0</span><span>+75%</span></div>
<div class="key">95% interval from {pct(lo)} to {pct(hi)}</div>
<p>{why}</p></article>""")
    deck = (
        '<div class="tools">'
        + "".join(buttons)
        + '</div><div class="stack" aria-live="polite">'
        + "".join(cases)
        + "</div>"
    )
    return (HERE / "layout.html").read_text().replace("@@CASES@@", deck)


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
