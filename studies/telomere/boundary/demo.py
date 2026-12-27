"""Generate the offline exhibit using only public aggregate metrics."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def render():
    def pct(x):
        return f"{x:.1%}".replace("-", "−")

    def pos(x):
        return 100 * (x + 0.2) / 0.6

    raw = json.loads((HERE / "results.json").read_text())["cohorts"]["5"]
    data = json.loads((HERE / "transfer.json").read_text())["refit"]
    buttons = []
    cases = []
    for key, title, label, description in [
        (
            "zero",
            "Equal copies",
            "Assume the two copies are equal",
            "Matching the chromosome copy helped. The interval only just clears zero.",
        ),
        (
            "technical",
            "Technical",
            "Use depth, read size and flanking span",
            "The advantage survived comparison with technical measures alone.",
        ),
        (
            "assembly",
            "Assembly + technical",
            "Also use the assembled telomere span",
            "Knowing the assembled span narrowed the gap. The advantage is uncertain.",
        ),
    ]:
        buttons.append(f'<button type="button" aria-controls="{key}">{title}</button>')
        est, lo, hi = data[key]
        if not -0.2 < lo <= est <= hi < 0.4:
            raise ValueError("plot limits")
        cls = "case unclear" if lo <= 0 else "case"
        cases.append(f"""<article id="{key}" class="{cls}">
<div class="figrow"><div><h3>{label}</h3><div class="key">95% interval from {pct(lo)} to {pct(hi)}</div></div><b>{pct(est)}</b></div>
<div class="plot" aria-hidden="true"><div class="band" style="left:{pos(lo)}%;width:{pos(hi) - pos(lo)}%"></div><div class="dot" style="left:{pos(est)}%"></div></div>
<div class="axis" aria-hidden="true"><span style="left:0">−20%</span><span style="left:33.333%">0</span><span style="left:66.667%">+20%</span><span style="left:100%">+40%</span></div>
<p>{description}</p></article>""")
    cols = []
    for key, title in [("nanopore", "Nanopore"), ("fiber", "Fiber-seq")]:
        t = raw[key]
        score = t["outcomes"]["span"]["scores"]["slope"]
        cols.append(
            f'<div><span class="cap">HiFi → {title}</span><strong>{pct(score["sign"])}</strong><p>{t["ends"]} ends in {t["samples"]} samples</p></div>'
        )
    deck = (
        '<div class="tools">'
        + "".join(buttons)
        + '</div><div class="stack" aria-live="polite">'
        + "".join(cases)
        + "</div>"
    )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@@CASES@@", deck)
        .replace("@@BETA@@", f"{data['slope'][0]:.3f}")
        .replace("@@COLS@@", "".join(cols))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
