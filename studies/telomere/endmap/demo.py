"""Build a script-free, local comparison from the archived checks."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
PANELS = {
    "blood": (
        "Blood",
        "All of Us · up to 2,311 people",
        "The map recovered 10 of the 12 shortest ends. The original investigators already reported a strong correlation with one source map.",
    ),
    "fish": (
        "Fluorescence",
        "Lymphocytes · 17 people",
        "The estimate favors the map, but the range includes a loss. Anatomy found more of the shortest ends in this imaging study.",
    ),
    "fibroblast": (
        "Fibroblasts",
        "Skin cells · 8 donors",
        "The average order carried over. Gains were smaller for individual donors. Six of these donors also supplied the paired samples below.",
    ),
    "ipsc": (
        "Stem cells",
        "Induced pluripotent cells · 6 donors",
        "Even a prediction that put every end in the middle did better. The external order failed on every donor when compared with anatomy.",
    ),
}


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


def plot(rows):
    text = """<svg viewBox="0 0 330 298" role="img" aria-label="Map versus observed percentiles for 38 ends. Higher values indicate longer telomeres.">
    <text x="41" y="13">Observed percentile</text>
    <path d="M41 26H301V250H41ZM41 138H301M171 26V250"/>
    <path class="zero" d="M41 250L301 26"/>
    <text x="11" y="30">100</text><text x="18" y="142">50</text><text x="23" y="254">0</text>
    <text x="38" y="266">0</text><text x="165" y="266">50</text><text x="289" y="266">100</text>
    <text x="171" y="289" text-anchor="middle">Map percentile</text>"""
    for a, x, y, _ in sorted(rows, key=lambda r: r[0] == "17q"):
        cx, cy = 41 + x * 260, 250 - y * 224
        special = a == "17q"
        text += f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{6 if special else 4.5}" class="{"mark" if special else "point"}"><title>{a} · Map {x * 100:.0f} · Observed {y * 100:.0f}</title></circle>'
        if special:
            text += f'<text x="{cx + 9:.2f}" y="{cy - 6:.2f}" class="label">17q</text>'
    return text + "</svg>"


def build():
    study = json.loads((HERE / "transfer.json").read_text())["results"]
    depth = json.loads((HERE / "depth.json").read_text())
    ip, labels, css = tabs("study", {k: v[0] for k, v in PANELS.items()}, ".pages")
    din, dl, dc = tabs(
        "depth", {"original": "Original depth", "equal": "20 reads each"}, ".bars"
    )
    panels = bars = ""
    for key, (_, label, note) in PANELS.items():
        result = study[key]
        values = result["vs"]["anatomy"]
        gain = values["gain"]
        lo, hi = values["paired"]
        panels += f"""<div class="view {key}">{plot(result["display"])}
        <aside><small>{label}</small><div class="number{"" if gain > 0 else " loss"}">{abs(gain):.1f}%</div>
        <b>{"Less" if gain > 0 else "More"} squared rank error than anatomy</b>
        <p>95% range for error reduction<br>{lo:+.1f}% to {hi:+.1f}%</p><p class="note">{note}</p></aside></div>"""
    for k, mode in [("original", "mean_full"), ("equal", "mean_20")]:
        bars += f'<div class="barpage {k}">'
        for label, idx in [("Fibroblasts", "fibroblast"), ("Stem cells", "ipsc")]:
            value = depth[mode][idx]
            bars += f'<div class="row"><span>{label}</span><div><i style="width:{100 * value:.2f}%"></i></div><strong>{value:.3f}</strong></div>'
        bars += "<p>Average rank correlation with the map. Zero means no rank association. One means identical order.</p></div>"
    html = (HERE / "layout.html").read_text()
    for k, v in {
        "inputs": ip,
        "labels": labels,
        "css": css + dc,
        "panels": panels,
        "depthinputs": din,
        "depthlabels": dl,
        "bars": bars,
    }.items():
        html = html.replace("%%" + k + "%%", v)
    return html


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    dest = HERE / "demo.html"
    if p.parse_args().check:
        if dest.read_text() != build():
            raise SystemExit("Demo changed")
        print("End map matches.")
    else:
        dest.write_text(build())
