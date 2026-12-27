"""Build the self-contained short-horizon comparison."""

import argparse
import json
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent


def read(file):
    return json.loads((HERE / (file + ".json")).read_text())


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def chart(scores, methods):
    rows = ""
    for key, label in methods:
        v = scores[key]
        focus = " focus" if key in ("linked", "plus") else ""
        rows += f'<div class="row{focus}"><span>{label}</span><div><i style="width:{v * 38:.3f}%"></i></div><strong>{v:.3f}</strong></div>'
    return "<div><small>Error · lower is better</small>" + rows + "</div>"


def page(key, label, target, main, follow, desc):
    if follow:
        x = read("history")[target]["all"]
        comparison = x["comparisons"]["plus_vs_mean"]
        methods = [
            ("mean", "Average"),
            ("plus", "Linked"),
            ("technical", "Reference"),
            ("own", "Own trend"),
            ("both", "Joint trend"),
        ]
        scores = x["rmse"]
        base = "running average"
    else:
        x = read("results")[target]
        comparison = x["comparisons"]["linked_vs_base"]
        methods = [
            ("repeat", "Repeat last"),
            ("history", "Average"),
            ("base", "Own history"),
            ("linked", "Linked"),
            ("joint", "Joint fit"),
        ]
        scores = {k: v["rmse"] for k, v in x["scores"].items()}
        base = "own history fit"
    gain = comparison["gain"]
    lo, hi = comparison["range"]
    return f"""<div class="view {key}">{chart(scores, methods)}<aside>
    <small>{label} · {main} forecasts</small>
    <div class="number {"loss" if gain < 0 else ""}">{signed(gain)}%</div>
    <p>Squared error reduction vs {base}<br>95% range {signed(lo)}% to {signed(hi)}%</p>
    <p class="note">{desc}</p></aside></div>"""


def render():
    inp, buttons, css = tabs(
        "view",
        {
            "raw": "Genomic",
            "scaled": "Cell-free",
            "refit": "Genomic · mean",
            "cap": "Cell-free · mean",
        },
        ".pages",
    )
    panels = "".join(
        [
            page(
                "raw",
                "Genomic",
                "genomic",
                16,
                False,
                "Averaging earlier readings did best. The linked forecast improved on the fitted control for two of five people.",
            ),
            page(
                "scaled",
                "Cell-free",
                "cell_free",
                15,
                False,
                "Here we predict in reverse. The link helped on average. Training both signals together increased error.",
            ),
            page(
                "refit",
                "Genomic",
                "genomic",
                16,
                True,
                "Start from the historical average. Adding the second signal made the forecast worse in all five leave-one-person-out refits.",
            ),
            page(
                "cap",
                "Cell-free",
                "cell_free",
                15,
                True,
                "Adding genomic readings helped against the average. Below, try replacing them with other people’s readings.",
            ),
        ]
    )
    alt, choices, css2 = tabs(
        "who", {"repeat": "Cell-free", "regression": "Genomic"}, ".bars"
    )
    plots = ""
    for name, target in [("repeat", "cell_free"), ("regression", "genomic")]:
        p = read("match")[target]
        rows = ""
        for k, title in [("matched", "Same person"), ("common_time", "Peers’ mean")]:
            v = p[k]
            rows += f'<div class="row"><span>{title}</span><div><i style="width:{v * 7:.3f}%"></i></div><strong>{signed(v)}%</strong></div>'
        plots += f"""<div class="barpage {name}"><div><small>Gain vs average · {p["transitions"]} forecasts</small>{rows}
        <p>Of 24 ways to assign the histories, {p["at_least_as_good"]} did at least as well as the correct match, including the match itself.</p></div></div>"""
    style = (
        (HERE.parent / "endmap/layout.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
        .replace("%%css%%", css + css2)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whose signal helps? · TeloBench</title>
<style>{style}
.pages .row{{grid-template-columns:110px 1fr 48px;margin:18px 0}}
.pages .row div{{background:#38595f}}.pages .row i{{background:#a5dcd4}}
.focus{{color:#ffcb81}}.pages .row.focus i{{background:#ffcb81}}
.detail .row{{grid-template-columns:106px 1fr 57px}}
.detail .row+.row i{{background:#167566}}
@media(max-width:690px){{.pages .row{{grid-template-columns:90px 1fr 44px;margin:12px 0}}
.row,label{{font-size:13px}}.detail .row{{grid-template-columns:91px 1fr 51px}}
aside{{min-height:198px}}}}
</style></head>
<body><header><b>TeloBench</b><span>BioTwinBench · Research</span></header>
<main><h1>Whose signal helps?</h1>
<p class="intro">Five people had repeat measurements during a simulated Mars mission on Earth. Can a second telomere reading help predict the next one? Switch the target or start from a running mean.</p>
<section>{inp}<div class="tabs">{buttons}</div><div class="pages">{panels}</div></section>
<p class="read">Bars show root mean squared error in log₂ units. The percentage compares squared errors before taking the square root. Positive means better. The mean views are follow-up tests. Reference uses the assay’s comparison signal alone for the update.</p>
<section class="detail"><div><small>Four people · matched days</small><h2>Swap the source</h2>
<p>Keep each person’s own history. Replace the extra signal with the other participants’ average deviation on the same day. Only some visits qualify, so these gains differ from the ones above.</p></div>
<div>{alt}<div class="tabs">{choices}</div><div class="bars">{plots}</div></div></section>
<footer>The signals come from genomic and cell-free DNA. The intervals resample five people with the fitted forecasts fixed. This tiny study cannot establish a personal aging rate or a biological mechanism.
<p><a href="README.md">Methods and replay</a> &nbsp; · &nbsp; <a href="https://doi.org/10.5281/zenodo.21859878">Lazaryan et al. · AMADEE-24</a> &nbsp; · &nbsp; <a href="../regions/demo.html">Compare tissues</a></p></footer>
</main></body></html>
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if p.parse_args().check:
        if path.read_text() != render():
            raise SystemExit("Demo changed")
        print("Mission demo matches.")
    else:
        path.write_text(render())
