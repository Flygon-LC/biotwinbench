"""Build the sample identity challenge, using only aggregate error summaries."""

import argparse

from .demo import HERE, change, read, tabs


def plot(data):
    def pos(x):
        return 100 * (x + 100) / 200

    rows = ""
    for k, label in [("matched", "Own sample"), ("unrelated", "Different family")]:
        v = data[k]
        gain = v["gain"]
        start, end = sorted((50, pos(gain)))
        lo, hi = map(pos, v["paired"])
        rows += f"""<div class="item"><p>{label}<b>{gain:+.1f}%</b></p>
        <div class="rail"><i style="left:{start}%;width:{end - start}%;background:{"#ffbf8e" if k == "unrelated" else "#91e5bd"}"></i>
        <em style="left:{lo}%;width:{hi - lo}%"></em></div>
        <div class="bound">95% range &nbsp; {v["paired"][0]:+.1f} to {v["paired"][1]:+.1f}%</div></div>"""
    return f"""<div><small>Error reduction vs age and gender</small>{rows}
    <div class="scale"><span>← Worse</span><span>0</span><span>Better →</span></div></div>"""


def panel(key, data, adjusted, target):
    label = "Plate-adjusted" if adjusted else "Raw"
    msg = (
        "After the study’s plate adjustment, using another family’s reading increased error on average. The range includes zero."
        if adjusted
        else "Even with the wrong person’s reading, the model kept much of its gain. Everyone in the comparison shared a batch with their substitute."
    )
    return f"""<div class="view {key}">{plot(data)}
    <aside><small>{label} · predicting {target}</small>
    <div class="number {"loss" if not adjusted else ""}">{data["unrelated"]["gain"]:+.1f}%</div>
    <p>using a different family’s sample</p><p>{msg}</p>
    <p class="note">Using the correct sample reduced error by {data["correct_vs_wrong"]["gain"]:.1f}% compared with the substitute.</p></aside></div>"""


def render():
    data = read("swap")
    labels = {
        "raw": "Blood · raw",
        "scaled": "Blood · adjusted",
        "refit": "Cheek · raw",
        "cap": "Cheek · adjusted",
    }
    inp, buttons, css = tabs("sample", labels, ".pages")
    panels = ""
    for i, key in enumerate(labels):
        target = "blood" if i < 2 else "cheek"
        panels += panel(
            key, data["adjusted" if i % 2 else "RGc"][target], bool(i % 2), target
        )
    info = read("split")["RGc"]
    switches, names, more = tabs(
        "direction", {"repeat": "Predict blood", "regression": "Predict cheek"}, ".bars"
    )
    sections = ""
    for c, k in [("repeat", "blood"), ("regression", "cheek")]:
        d = info[k]["difference"]["vs"]
        sections += f"""<div class="barpage {c}"><p>Reduction in error on differences between people from separate families in one batch</p>
        <p>Versus using only the batch signal<br><strong>{change(d["batch"])}</strong></p>
        <p>Versus learning the individual weight locally<br><strong>{change(d["free"])}</strong></p></div>"""
    style = (
        (HERE.parent / "endmap/layout.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
        .replace("%%css%%", css + more)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>The wrong sample test · TeloBench</title>
<style>{style}
h1{{text-wrap:balance}}.item p,.scale{{display:flex;justify-content:space-between}}.item p{{margin:13px 0 6px}}.item b,.bound,strong{{font-variant-numeric:tabular-nums}}
.rail{{position:relative;height:23px;border-radius:6px;background:#264852}}
.rail:after{{content:"";position:absolute;left:50%;top:-4px;bottom:-4px;border-left:1px solid #fcfce5}}
.rail i,.rail em{{position:absolute;top:0;bottom:0;border-radius:3px}}.rail em{{top:10px;bottom:auto;height:3px;background:white;box-shadow:0 0 2px #193632}}
.scale,.bound{{font-size:13px;color:#cde1db}}.scale{{font-weight:bold;margin-top:12px}}.bound{{text-align:right;margin-top:5px}}
.detail small{{display:block;margin-bottom:6px}}.barpage p{{margin-top:5px}}
@media(max-width:690px){{.view{{gap:20px}}.item p{{font-size:15px}}.bound{{font-size:12px}}.number{{margin-top:5px}}}}
</style></head><body>
<header><b>TeloBench</b><span>BioTwinBench · Research</span></header>
<main><h1>The wrong sample test</h1>
<p class="intro">Could you predict a blood telomere reading using <b>someone else’s cheek sample</b>? We tried every substitute from a different family in the same lab batch. Switch to the plate-adjusted readings to see what changes.</p>
<section aria-label="Measurement and direction">{inp}<div class="tabs">{buttons}</div>
<div class="pages">{panels}</div></section>
<p class="read">68 people · 15 eligible batches. Each person’s family and assay batch stayed out of training. Bars show how much a regression reduced mean squared log error. White lines show paired 95% bootstrap ranges. The lab’s plate adjustment could use information from the full study, so that comparison is exploratory.</p>
<section class="detail" aria-label="Matching effect"><div><small>Simulator check · raw readings</small>
<h2>What belongs to the person?</h2><p>We separated each batch average from the person’s deviation. Giving that deviation a weight from another tissue study helped in both directions. A regression that learned the weight locally remained competitive.</p></div>
<div>{switches}<div class="tabs">{names}</div><div class="bars">{sections}</div></div></section>
<footer>The two tissues were sampled at the same visit. Shared lab conditions and differences between the people in each batch can both affect predictions. These scores cannot tell us how quickly someone ages.
<p><a href="FINDINGS.md">Methods and results</a> &nbsp; · &nbsp; <a href="demo.html">Explore the follow-up tests</a> &nbsp; · &nbsp; <a href="https://doi.org/10.6084/m9.figshare.13872683.v2">Hastings · Figshare</a></p></footer>
</main></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = HERE / "identity.html"
    if parser.parse_args().check:
        if path.read_text() != render():
            raise SystemExit("Sample comparison changed")
        print("Sample comparison matches.")
    else:
        path.write_text(render())
