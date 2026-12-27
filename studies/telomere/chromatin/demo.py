"""Render an offline comparison from the matched aggregate results."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def pct(x):
    return f"{x:.1%}".replace("-", "−")


def render():
    buttons = []
    cards = []
    results = json.loads((HERE / "power.json").read_text())["results"]
    for i, r in enumerate(results):
        label = f"{i}–{i + 1} kb"
        buttons.append(
            f'<button type="button" aria-controls="region{i}">{label}</button>'
        )
        lines = []
        for key, title in [
            ("full", "All sites"),
            ("thin", "Random sites"),
            ("circular", "Random clusters"),
            ("interior", "Intact repeats"),
        ]:
            est, lo, hi = r[key]["pairs"]["gain"]
            if not -0.2 < lo <= est <= hi < 0.2:
                raise ValueError("Plot limits")
            style = "row" if est > 0 else "row loss"
            lines.append(f"""<div class="{style}"><div class="figrow"><span>{title}</span><b>{pct(est)}</b></div>
<div class="plot" aria-hidden="true"><div class="band" style="left:{50 + 250 * lo}%;width:{250 * (hi - lo)}%"></div><div class="dot" style="left:{50 + 250 * est}%"></div></div>
<div class="key">95% interval from {pct(lo)} to {pct(hi)}</div></div>""")
        a, l, h = r["interior"]["refit"]["gain"]
        cards.append(f"""<article id="region{i}" class="case">
<div class="cap">{label} · {r["ends"]} paired ends · {r["windows"]:,} windows</div>
<div class="axis"><span>−20% worse</span><span>0</span><span>20% better</span></div>
{"".join(lines)}
<p>After retraining on intact repeats, the change in error saved versus equal copies was {pct(a)}. The interval runs from {pct(l)} to {pct(h)}.</p>
</article>""")
    deck = (
        '<div class="tools">'
        + "".join(buttons)
        + '</div><div class="stack" aria-live="polite">'
        + "".join(cards)
        + "</div>"
    )
    return (HERE / "layout.html").read_text().replace("@@CASES@@", deck)


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
