"""Build a script-free explorer using only published aggregate scores."""

import argparse
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent


def tabs(group, labels, cls):
    inputs = buttons = css = ""
    for i, (key, label) in enumerate(labels.items()):
        inputs += f'<input type="radio" name="{group}" id="{key}" {"checked" if i == 0 else ""}>'
        buttons += f'<label for="{key}">{label}</label>'
        css += f"""#{key}:checked~.tabs label[for="{key}"]:before{{opacity:1}}
#{key}:focus-visible~.tabs label[for="{key}"]{{outline:3px solid #bb5024}}
#{key}:checked~{cls} .{key}{{opacity:1;visibility:visible;transition-delay:0s}}
"""
    return inputs, buttons, css


def pct(v):
    return f"{v:.1f}%".replace("-", "−")


def interval(a):
    return " to ".join(pct(v) for v in a)


def plot(estimate, lo, hi):
    if not -18 <= lo < 0 < hi <= 18:
        raise ValueError("Recheck interval scale")

    def loc(x):
        return 174 + x * 7.85

    svg = '<svg role="img" aria-label="Error reduction with participant resampling interval" viewBox="0 0 348 159">'
    svg += '<text x="8" y="18" fill="#ffd28d">More error</text><text x="340" y="18" text-anchor="end" fill="#a2e5cd">Less error</text>'
    svg += '<path stroke="#9ab7c3" stroke-width="1" d="M20 117 H328 M174 28 V120" stroke-dasharray="3 3"/>'
    for t in [-18, -9, 0, 9, 18]:
        svg += f'<text x="{loc(t)}" y="139" text-anchor="middle">{t}%</text>'
    for a, b, color in [(lo, 0, "#ffd28d"), (0, hi, "#a2e5cd")]:
        svg += f'<path stroke="{color}" d="M{loc(a)} 66 H{loc(b)}" stroke-width="5"/>'
    for n in [lo, hi]:
        svg += f'<path stroke="#fffdf6" d="M{loc(n)} 58 v16" stroke-width="2"/><text x="{loc(n)}" y="96" text-anchor="middle">{pct(n)}</text>'
    return (
        svg
        + f'<circle cx="{loc(estimate)}" cy="66" r="8" fill="#fffdf6" stroke="#182e41" stroke-width="3"/><text x="{loc(estimate)}" y="46" fill="#fffdf6" text-anchor="middle">{pct(estimate)}</text></svg>'
    )


def render():
    d = json.loads((HERE / "results.json").read_text())
    labels = {
        "raw": "TCGA · polymerase",
        "scaled": "Singapore · polymerase",
        "refit": "TCGA · shelterin",
        "cap": "Singapore · shelterin",
    }
    ii, ll, css = tabs("chapter", labels, ".pages")
    ia, la, ca = tabs(
        "contrast", {"repeat": "Survival", "regression": "Recurrence"}, ".bars"
    )
    pages = ""
    for k, name in labels.items():
        site, panel = name.split(" · ")
        r = d[site][panel]
        gain = r["gain"]["context"]
        lo, hi = r["range"]["context"]
        desc = f"{r['n']} pairs. The model estimates " + (
            "POLE and POLD1 separately."
            if panel == "polymerase"
            else "six shelterin genes, one at a time."
        )
        color = "#a2e5cd" if gain > 0 else "#ffd28d"
        direction = "less" if gain > 0 else "more"
        pages += f'<div class="view {k}"><div><small>{escape(name)}</small><div class="number" style="color:{color}">{abs(gain):.2f}%</div><p>{direction} squared error</p><p class="ci">{desc}</p></div><div class="plot">{plot(gain, lo, hi)}</div></div>'
    bars = ""
    for tag, endpoint in [("repeat", "survival"), ("regression", "recurrence")]:
        r = d[endpoint]
        loss = r["loss"]
        delta = r["gain"]["context"]
        lo, hi = r["range"]["context"]
        bars += f'<div class="barpage {tag}"><div class="pair"><small>Model</small><small>Context</small><small>+ Shelterin</small></div><div class="pair"><b>Log score</b><strong>{-loss["context"]:.3f}</strong><strong>{-loss["paired"]:.3f}</strong></div>'
        bars += f"<p>{r['events'][1]} events among {r['people'][1]} people. The score changed by {delta:+.3f} per event. The 95% range was {lo:+.3f} to {hi:+.3f}.</p></div>"
    w = json.loads((HERE / "within.json").read_text())["GSE36376"]
    within = f"Adding shelterin lowered error by {w['gain']['shelterin']:.2f}% against the detailed model. But {100 * w['shelterin']['matched']['tail']:.0f}% of similar gene panels did at least as well. The full model had {abs(w['gain']['vs_core']):.1f}% higher error than a simple model."
    rep = json.loads((HERE / "replication.json").read_text())
    cohorts = ""
    for key in ["TCGA", "Singapore", "GSE124535", "GSE144269"]:
        a = (d if key in d else rep)[key]["polymerase"]
        cohorts += f'<div class="pair"><b>{key}</b><strong>{a["gain"]["context"]:+.2f}%</strong><strong>{a["gain"]["tumor"]:+.2f}%</strong></div><span class="caption">{a["n"]} pairs · range vs context {interval(a["range"]["context"])}</span>'
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "css": css + ca,
        "views": pages,
        "inputs": ii,
        "labels": ll,
        "choices": ia,
        "names": la,
        "bars": bars,
        "within": within,
        "cohorts": cohorts,
    }.items():
        layout = layout.replace("%%" + k + "%%", v)
    if "%%" in layout:
        raise ValueError("Unfilled demo")
    return layout


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if p.parse_args().check:
        if render() != path.read_text():
            raise SystemExit("Demo changed")
        print("Demo matches saved results.")
    else:
        path.write_text(render())
