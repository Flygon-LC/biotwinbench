"""Render the replication timing study without any external resources."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def pct(x):
    return f"{x:.1%}".replace("-", "−")


def render():
    def read(k):
        return json.loads((HERE / (k + ".json")).read_text())

    data = read("age")
    checks = read("checks")
    buttons = []
    cases = []
    for i, (name, title, source, why) in enumerate(
        [
            (
                "Regions",
                "Predicting copy order",
                data["timing"]["gains"]["pooled_prior vs pooled"],
                "Adding earlier telomere maps helped a model that averaged 15 cell lines across four regions near each end.",
            ),
            (
                "Full model",
                "Predicting copy order",
                checks["separate"]["tracks_structure"],
                "Keeping all 60 regional values and eight structural variables nearly erased the gain. Changing the weight of the timing map after seeing the result gave a larger gain.",
            ),
            (
                "Blood",
                "Predicting an age association",
                data["age"]["gains"]["earlier_length vs length"],
                "The same maps added no clear benefit to a model using typical telomere length to predict how blood measurements differ with age.",
            ),
        ]
    ):
        buttons.append(f'<button type="button" aria-controls="case{i}">{name}</button>')
        a = source["gain"]
        lo, hi = source["interval"]
        if not -0.25 < lo <= a <= hi < 0.60:
            raise ValueError("Plot range")
        cls = "case" if lo > 0 else "case loss"
        cases.append(f"""<article id="case{i}" class="{cls}">
<div class="figrow"><h3>{title}</h3><b>{pct(a)}</b></div>
<div class="plot" aria-hidden="true"><div class="band" style="left:{(lo + 0.25) / 0.0085}%;width:{(hi - lo) / 0.0085}%"></div><div class="dot" style="left:{(a + 0.25) / 0.0085}%"></div></div>
<div class="axis"><span>−25%</span><span style="left:29.4118%">0</span><span>+60%</span></div>
<div class="key">95% interval from {pct(lo)} to {pct(hi)}</div>
<p>{why}</p></article>""")
    tiles = []
    for chrom, (a, b, z) in zip(
        [*range(1, 13), *range(16, 21)], checks["earlier"], strict=True
    ):
        status = "unclear" if z == "tie" else "ok"
        if status == "ok" and (a != b or a != z):
            raise ValueError("Reassess concordance")
        title = f"Chromosome {chrom}. Earlier maps {a} and {b}. Test {z}."
        tiles.append(
            f'<div class="tile {status}" title="{title}" aria-label="{title}">{chrom}<strong>{z if z != "tie" else "–"}</strong></div>'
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
        .replace("@@TILES@@", "".join(tiles))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
