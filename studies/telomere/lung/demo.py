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
    if not -45 <= lo < 0 < hi <= 45:
        raise ValueError("Recheck interval scale")

    def loc(x):
        return 174 + x * 3.35

    svg = '<svg role="img" aria-label="Error reduction with participant resampling interval" viewBox="0 0 348 159">'
    svg += '<text x="8" y="18" fill="#ffd28d">More error</text><text x="340" y="18" text-anchor="end" fill="#a2e5cd">Less error</text>'
    svg += '<path stroke="#9ab7c3" stroke-width="1" d="M20 117 H328 M174 28 V120" stroke-dasharray="3 3"/>'
    for t in [-40, -20, 0, 20, 40]:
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
    data = json.loads((HERE / "results.json").read_text())
    a = data["lung"]
    b = data["paired"]
    c = data["cells"]["scores"]
    tags = {
        "raw": "Even odds",
        "scaled": "Local fit",
        "refit": "Flexible fit",
        "cap": "Two groups",
    }
    ii, ll, css = tabs("chapter", tags, ".pages")
    ia, la, ca = tabs(
        "contrast", {"repeat": "Same US rule", "regression": "Refit on blood"}, ".bars"
    )
    pages = ""
    for key, base, note in [
        ("raw", "flat", "Both people get an equal chance of having the earlier event."),
        (
            "scaled",
            "local",
            "Learn the trend from the other people’s ranked lung readings.",
        ),
        ("refit", "flex", "Let that local trend bend by fitting a cubic curve."),
        ("cap", "median", "Use a simpler US rule that splits readings at the middle."),
    ]:
        k = "lung vs " + base
        val = a["gain"][k]
        lo, hi = a["ranges"][k]
        direction = "less" if val > 0 else "more"
        pages += f'<div class="view {key}"><div><small>Against {escape(tags[key])}</small><div class="number">{pct(abs(val))}</div><p>{direction} error with four groups</p><p class="ci">{note}</p></div><div class="plot">{plot(val, lo, hi)}</div></div>'
    bars = ""
    for key, x, u, v, w in [
        ("repeat", "blood", "Blood", "lung", "Lung"),
        ("regression", "fit_blood", "Blood", "anchored", "Blood + lung"),
    ]:
        k = v + " vs " + x
        lo, hi = b["ranges"][k]
        bars += f'<div class="barpage {key}"><div class="pair"><small>Error</small><small>{u}</small><small>{w}</small></div><div class="pair"><b>252 pairs</b><strong>{b["scores"][x]["error"]:.3f}</strong><strong>{b["scores"][v]["error"]:.3f}</strong></div>'
        note = (
            "Using lung instead of blood"
            if key == "repeat"
            else "Adding the fixed lung forecast to a refitted blood model"
        )
        bars += f"<p>{note} reduced error by {pct(b['gain'][k])}. The 95% range was {pct(lo)} to {pct(hi)}.</p></div>"
    tissue = "".join(
        f'<div class="pair"><b>{name}</b><strong>{c[prefix + "at2"]["error"]:.3f}</strong><strong>{c[prefix + "neighbor"]["error"]:.3f}</strong></div>'
        for name, prefix in [("Preserved", ""), ("Scarred", "scar_")]
    )
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "css": css + ca,
        "views": pages,
        "inputs": ii,
        "labels": ll,
        "choices": ia,
        "names": la,
        "bars": bars,
        "tissue": tissue,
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
