"""Generate the self-contained comparison of two imaging studies and short tails."""

import argparse
import json

from .demo import tabs
from .sources import HERE


def tile(pair, number):
    arm, pred, *obs = pair
    hit = pred * obs[number] > 0
    if pred == 0 or obs[number] == 0:
        raise ValueError("A tie needs explicit labeling")
    x, y = ("p" if v < 0 else "q" for v in (pred, obs[number]))
    return f"""<div class="tile {"hit" if hit else "miss"}" aria-label="Chromosome {arm}. Predicted {x}, measured {y}."><span>{arm}</span><b>{x} → {y}</b></div>"""


def build():
    bridge = json.loads((HERE / "bridge.json").read_text())
    contrast = bridge["contrast"]
    tail = json.loads((HERE / "tail.json").read_text())["results"]
    labels = {"healthy": "32 adults · Samassekou", "wise": "17 people · Wise"}
    first, buttons, style = tabs("study", labels, ".pages")
    views = ""
    for i, k in enumerate(labels):
        s = contrast[k]
        stats = bridge["results"][k]["compare"]["both_vs_imaging"]
        delta = stats["gain"]
        lo, hi = stats["paired"]
        grid = "".join(tile(pair, i) for pair in contrast["pairs"])
        views += f"""<div class="view {k}"><div><div class="grid">{grid}</div><div class="legend">Chromosome &nbsp; · &nbsp; Prediction → Measurement</div></div>
        <aside><small>Pairs in the right order</small><div class="number">{s["correct"]:.0f} / {s["n"]}</div>
        <p>Always guessing p gets {s["always_p"]:.0f} right. Copying the other imaging study gets {s["other"]:.0f} right.</p>
        <p class="note">Across all 38 ends, adding the map to a model with anatomy and the other study’s ranks <b>{"cut" if delta > 0 else "raised"} squared rank error by {abs(delta):.1f}%</b>.</p>
        <p>95% range for error reduction<br>{lo:+.1f}% to {hi:+.1f}%</p></aside></div>"""
    cases = {
        "fibroblast": ("Skin cells", "8 donors · disjoint readings"),
        "ipsc": ("Stem cells", "6 paired donors · disjoint readings"),
        "replicate": ("Repeat", "One reference sample · second run"),
        "later": ("Later", "One cell line · five later profiles"),
    }
    inputs, pills, css = tabs("sample", {k: v[0] for k, v in cases.items()}, ".bars")
    charts = ""
    for k, (_, label) in cases.items():
        d = tail[k]
        charts += f'<div class="barpage {k}"><small>{label}</small>'
        for key, name in [
            ("q25", "Carry Q25"),
            ("spread", "No map"),
            ("full", "With map"),
        ]:
            value = d["mse"][key]
            charts += f'<div class="row"><span>{name}</span><div><i style="width:{1000 * value:.3f}%"></i></div><strong>{value:.4f}</strong></div>'
        lo, hi = d["comparisons"]["full_vs_spread"]["paired"]
        charts += f"<p>95% range for the map’s added gain<br>{lo:+.2f}% to {hi:+.2f}%</p></div>"
    base = (
        (HERE / "layout.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
        .replace("%%css%%", style + css)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which end runs short? · TeloBench</title>
<style>{base}
.study .tabs{{grid-template-columns:1fr 1fr}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}}
.tile{{font:500 12px ui-monospace,monospace;display:grid;border-radius:7px;gap:3px;padding:7px 9px;background:#1c5052;color:#a7efd5}}
.tile b{{font:600 19px system-ui;white-space:nowrap;letter-spacing:-.03em}}
.miss{{background:#623c31;color:#ffcb9a}}
.legend{{text-align:center;font-size:13px;color:#d6e8e1;margin-top:12px}}
.barpage small{{margin-bottom:8px}}.row+.row i{{background:#537b85}}.row+.row+.row i{{background:#167566}}.row i{{background:#947043}}
.detail .row{{grid-template-columns:82px 1fr 56px}}aside b{{color:#fff}}footer{{padding-top:15px;border-top:1px solid #c4cfc7}}
@media(max-width:480px){{.grid{{gap:4px}}.tile{{padding:5px}}.tile b{{font-size:16px}}.study label{{font-size:13px}}.legend{{font-size:12px}}}}
</style></head><body><header><b>TeloBench</b><span>BioTwinBench / Research</span></header>
<main><h1>Which end runs short?</h1>
<p class="intro">Each chromosome has two ends, p and q. We used DNA sequencing studies to predict which end would have the shorter telomere, then checked published averages from microscope images. Switch studies to see which calls change.</p>
<section aria-label="Imaging study" class="study">{first}<div class="tabs">{buttons}</div><div class="pages">{views}</div></section>
<p class="read">Green calls match. Orange calls miss. Sixteen chromosomes have both ends on the map. Six more have one. The two studies disagree on four pairs. The map missed chromosome 16 in both.</p>
<section class="detail" aria-label="First quartile prediction"><div><h2>Does it help in one sample?</h2>
<p>For each end, a quarter of the measured lengths fall at or below Q25. We predicted the rank of that cutoff across ends. A model using the sample’s own measurements did most of the work. Adding the map gave no consistent gain.</p><p>Carry Q25 reuses the first ranking. Shorter bars mean less squared rank error. The scale runs from 0 to 0.10.</p></div>
<div>{inputs}<div class="tabs">{pills}</div><div class="bars">{charts}</div></div></section>
<footer>Exploratory comparisons. The ranges resample chromosomes, or donors for the split readings. They leave the fitted models fixed. Neither test measures cancer risk or longevity.
<p><a href="FINDINGS.md">Methods and data</a> &nbsp; · &nbsp; <a href="demo.html">Original four studies</a> &nbsp; · &nbsp; <a href="https://doi.org/10.1593/neo.11358">Samassekou</a> &nbsp; · &nbsp; <a href="https://doi.org/10.1371/journal.pone.0006013">Wise</a> &nbsp; · &nbsp; <a href="https://doi.org/10.1038/s41467-024-48917-7">Schmidt</a></p></footer></main></body></html>
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    dest = HERE / "crossing.html"
    if p.parse_args().check:
        if dest.read_text() != build():
            raise SystemExit("Comparison changed")
        print("Cross-study demo matches.")
    else:
        dest.write_text(build())
