"""Build an offline comparison from participant-free summaries."""

import argparse
import json
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / (name + ".json")).read_text())


def change(data):
    a, b = data["paired"]
    return f"{data['gain']:+.1f}% ({a:+.1f} to {b:+.1f})".replace("-", "−")


def panel(key, data, variant, note):
    stat = data["pairs"][variant]
    total, n = stat["count"], stat["nonpositive"]
    if variant == "bounded":
        first, second = (data["vs"][k] for k in ("base", "joint"))
    else:
        first, second = (
            data["refits"][variant + "_vs_" + k] for k in ("base", "joint")
        )
    dots = "".join(
        f'<circle cx="{8 + 14 * (i % 23)}" cy="{8 + 14 * (i // 23)}" r="4.8" class="{"mark" if i < n else ""}"/>'
        for i in range(total)
    )
    return f"""<div class="view {key}">
    <div><svg viewBox="0 0 324 170" role="img" aria-label="{n} out of {total} refits lost the gain">{dots}</svg>
    <p class="legend">● Lower error &nbsp; <span>● Same or worse</span></p></div>
    <aside><small>Gain lost after dropping a pair</small>
    <div class="number {"loss" if n else ""}">{n} / {total}</div>
    <p>{note}</p><p class="note">Full sample · error reduction<br>
    <b>{change(first)}</b> vs baseline<br><b>{change(second)}</b> vs joint regression</p></aside></div>"""


def comparison(key, data, other, title):
    def row(k, label):
        value = data["scores"][k]["mse"]
        return f'<div class="row"><span>{label}</span><div><i style="width:{value / 0.04 * 100:.3f}%"></i></div><strong>{value:.4f}</strong></div>'

    return f"""<div class="barpage {key}"><div>
    {row("fixed", "Age curve")}{row(other, title)}
    <p>Change in error in favor of the age curve<br><b>{change(data["vs"][other])}</b></p>
    </div></div>"""


def render():
    fixed, tuned = (read(x)["blood"] for x in ("precision", "tuning"))
    age = read("results")["dutch"]
    labels = {
        "raw": "Original",
        "scaled": "Corrected",
        "refit": "Retuned",
        "cap": "Retuned + cap",
    }
    inputs, buttons, css = tabs("update", labels, ".pages")
    pages = "".join(
        [
            panel(
                "raw",
                fixed,
                "raw",
                "Small training groups can make a single oral reading count too much.",
            ),
            panel(
                "scaled",
                fixed,
                "scaled",
                "Reduce the weight of readings with more uncertain estimates. The full sample loses some accuracy.",
            ),
            panel(
                "refit",
                tuned,
                "scaled",
                "Tune the baseline on training participants in every split. Keep the correction in place.",
            ),
            panel(
                "cap",
                tuned,
                "bounded",
                "Also limit extreme readings to two corrected units in either direction.",
            ),
        ]
    )
    switches, names, extra = tabs(
        "control",
        {"repeat": "Repeat reading", "regression": "Local regression"},
        ".bars",
    )
    bars = comparison("repeat", age, "persist", "Repeat") + comparison(
        "regression", age, "local2", "Regression"
    )
    style = (
        (HERE.parent / "endmap/layout.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
        .replace("%%css%%", css + extra)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When two people change the answer · TeloBench</title>
<style>{style}
.legend{{color:#93e0c7;text-align:center;font-size:14px}}.legend span{{color:#ffc578}}
aside b{{font-variant-numeric:tabular-nums}}.note{{font-size:14px}}.row{{grid-template-columns:85px 1fr 53px}}
@media(max-width:690px){{.detail .tabs{{margin-top:6px}}.legend{{margin-bottom:0}}.pages svg{{max-width:290px}}}}
</style></head><body>
<header><b>TeloBench</b><span>BioTwinBench · Research</span></header>
<main><h1>When two people change the answer</h1>
<p class="intro">Can an oral sample help predict a blood telomere reading? In Iowa, 24 people gave blood before and after surgery. Only 12 also had an earlier oral sample. We removed every possible pair of people and refit the models each time.</p>
<section aria-label="Iowa blood test">{inputs}<div class="tabs">{buttons}</div>
<div class="pages">{pages}</div></section>
<p class="read">Each dot counts one overlapping subset of 22 people. Gold marks a lost gain over a baseline using the first blood reading, age, sex and sample availability. Joint regression also uses the oral readings. We designed the correction after seeing the failures. The comparison with joint regression remains uncertain.</p>
<section class="detail" aria-label="Childhood test"><div><small>Netherlands · 112 children</small>
<h2>How tough is the comparison?</h2><p>We used a published age curve and a second study to forecast readings at age two from three months. Switch to a regression fitted on the other children’s first readings, sex and later outcomes.</p></div>
<div>{switches}<div class="tabs">{names}</div><small>Mean squared error · lower is better</small>
<div class="bars">{bars}</div></div></section>
<footer>Both studies measure relative telomere signal. Errors use log ratios. Positive percentages mean less squared error. Parentheses show paired 95% bootstrap ranges holding predictions fixed. Surgery samples cover a short interval. Neither study establishes a cause of aging or cancer.
<p><a href="README.md">Methods and limitations</a> &nbsp; · &nbsp; <a href="https://doi.org/10.25820/data.007801">Carver et al. · Iowa Research Online</a> &nbsp; · &nbsp; <a href="https://doi.org/10.1371/journal.pone.0246400">Dutch study</a></p></footer></main></body></html>
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    out = HERE / "demo.html"
    if p.parse_args().check:
        if render() != out.read_text():
            raise SystemExit("Demo changed")
        print("Tracking demo matches.")
    else:
        out.write_text(render())
