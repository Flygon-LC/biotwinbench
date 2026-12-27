"""Generate a no-script exploration of the paired order comparisons."""

import argparse
import json
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent


def load(name):
    return json.loads((HERE / (name + ".json")).read_text())


def sign(n):
    return f"{n:+.1f}".replace("-", "−")


def band(stat):
    return f"{sign(stat[0])} [{sign(stat[1])}, {sign(stat[2])}]"


def chart(d):
    rows = ""
    for k, name in [
        ("calibration", "Baseline"),
        ("raw", "Copy order"),
        ("linked", "Linked"),
        ("slope", "Fitted slope"),
        ("joint", "Joint ridge"),
    ]:
        estimate, lo, hi = d["accuracy"][k]
        rows += f"""<div class="range {"highlight" if k == "linked" else ""}">
        <span>{name}</span><i><em style="left:{lo}%;width:{hi - lo}%"></em>
        <b style="left:{estimate}%"></b></i><strong>{estimate:.1f}%</strong></div>"""
    return f"""<div class="plot"><small>Correct ordering · higher is better</small>{rows}
        <div class="range ticks"><span></span><div><span>0</span><span>50</span><span>100%</span></div></div></div>"""


def card(key, d, site, note):
    delta = d["delta"]["linked_vs_calibration"]
    return f"""<div class="view {key}">{chart(d)}
    <aside><small>{site} · {d["pairs"]:,} pairs</small>
    <div class="number">{sign(delta[0])} <span>points</span></div>
    <p>Linked model vs baseline<br>95% range {sign(delta[1])} to {sign(delta[2])} points</p>
    <p class="note">{note}</p></aside></div>"""


def render():
    d = load("order")
    modes = {
        "raw": "15 tissues",
        "scaled": "Age & sex matched",
        "refit": "Blood & cheek",
        "cap": "Plate-adjusted",
    }
    inp, buttons, css = tabs("comparison", modes, ".pages")
    panels = "".join(
        [
            card(
                "raw",
                d["all"]["donor"],
                "GTEx",
                "The linked model roughly tied a simpler fit. The range against baseline includes a small loss.",
            ),
            card(
                "scaled",
                d["strict"]["donor"],
                "GTEx subset",
                "Both people have the same recorded sex and age decade. Fewer comparisons make the size of the gain uncertain.",
            ),
            card(
                "refit",
                d["fgds"],
                "FGDS",
                "In a separate study, the link helped over age and gender. Copying the other tissue’s order worked just as well.",
            ),
            card(
                "cap",
                d["adjusted"],
                "FGDS · same people",
                "Here we use the study’s plate-adjusted values. A shared shift cancels when we compare two readings from one batch.",
            ),
        ]
    )
    choices, names, other = tabs(
        "uncertainty",
        {"repeat": "Resample donors", "regression": "Resample batches"},
        ".bars",
    )
    cross = load("crossfit")["subsets"]
    bars = ""
    for k, kind in [("repeat", "donor"), ("regression", "container")]:
        c = cross[kind]
        bars += f"""<div class="barpage {k}"><div>
            <p>Copy order · GTEx</p>"""
        for tag, title in [("all", "All pairs"), ("strict", "Matched")]:
            percent = c[tag]["raw"][0]
            bars += f'<div class="row"><span>{title}</span><div><i style="width:{percent}%"></i></div><strong>{percent:.1f}%</strong></div>'
        bars += f"<p>Difference in points with 95% range<br><b>{band(c['all_minus_strict']['raw'])}</b></p></div></div>"
    style = (
        (HERE.parent / "endmap/layout.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
        .replace("%%css%%", css + other)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Does the order carry over? · TeloBench</title>
<style>{style}
h1{{text-wrap:balance}}.range{{display:grid;grid-template-columns:89px 1fr 49px;gap:7px;align-items:center;margin:16px 0;font-size:14px}}
.plot small{{color:#cde1db}}.range strong{{text-align:right}}.range i{{position:relative;height:2px;background:#3d5c63}}.range i:before{{content:"";position:absolute;height:38px;left:50%;top:-18px;border-left:1px dashed #799497}}
.range em,.range b{{position:absolute;background:#d2e4e2;top:-1px;height:4px;border-radius:6px}}
.range b{{top:-5px;width:12px;height:12px;transform:translateX(-50%);border:2px solid #12333b}}
.highlight{{color:#ffc881;font-weight:bold}}.highlight b,.highlight em{{background:#ffc881}}
.ticks{{margin:0}}.ticks div{{display:flex;justify-content:space-between;color:#cde1db;font-size:12px}}
.number span{{font-size:.55em}}.number{{color:#ffc881}}.row{{grid-template-columns:76px 1fr 52px}}
.detail h2{{margin-top:7px}}.detail .tabs{{margin:0}}.barpage b,strong{{font-variant-numeric:tabular-nums}}
@media(max-width:690px){{.range{{margin:12px 0;font-size:13px;grid-template-columns:73px 1fr 44px}}.range i:before{{height:31px;top:-15px}}.ticks{{margin:0}}.view{{gap:20px}}aside{{min-height:180px}}}}
</style></head>
<body><header><b>TeloBench</b><span>BioTwinBench · Research</span></header>
<main><h1>Does the order carry over?</h1>
<p class="intro">We compared two tissues in the same two people. If one person has a higher telomere reading in the first tissue, can we predict who has the higher reading in the second?</p>
<section aria-label="Study comparison">{inp}<div class="tabs">{buttons}</div><div class="pages">{panels}</div></section>
<p class="read">Dots show accuracy and lines show 95% bootstrap ranges. The dashed line marks chance. The linked model adds the other tissue’s reading to the baseline. Copy order uses only its rank. Both tissues were measured around the same time.</p>
<section class="detail" aria-label="Sensitivity to matching">
<div><small>One lab control</small><h2>Hold the batch fixed</h2><p>For each tissue, compare people measured in the same lab container. GTEx used a different container for the second tissue. Matching on age decade and sex as well leaves fewer pairs. The difference between the two groups is uncertain.</p></div>
<div>{choices}<div class="tabs">{names}</div><div class="bars">{bars}</div></div></section>
<footer>These are overlapping pairs. GTEx includes 640 donors in the main comparison. The Female Growth and Development Study (FGDS) includes 68 people paired across families within 15 assay groups. The GTEx baseline uses age band, sex and circumstances of death. The FGDS baseline uses age and reported gender. This retrospective analysis cannot establish aging rate or cause.
<p><a href="README.md">Results and replay</a> &nbsp; · &nbsp; <a href="../tracking/identity.html">Try the wrong sample test</a> &nbsp; · &nbsp; <a href="https://doi.org/10.1126/science.aaz6876">GTEx study</a> &nbsp; · &nbsp; <a href="https://doi.org/10.3389/fgene.2021.728603">FGDS study</a></p></footer>
</main></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if parser.parse_args().check:
        if path.read_text() != render():
            raise SystemExit("Regional demo changed")
        print("Regional demo matches.")
    else:
        path.write_text(render())
