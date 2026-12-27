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
    if not -40 <= lo < 0 < hi <= 40:
        raise ValueError("Recheck interval scale")

    def loc(x):
        return 174 + x * 3.5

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
    d = json.loads((HERE / "results.json").read_text())
    f = json.loads((HERE / "later.json").read_text())
    labels = {
        "raw": "US · refit",
        "scaled": "Italy · refit",
        "refit": "US · repeat",
        "cap": "Italy · repeat",
    }
    ii, ll, css = tabs("chapter", labels, ".pages")
    ia, la, ca = tabs(
        "contrast",
        {"repeat": "All 15 variants", "regression": "13 matching labels"},
        ".bars",
    )
    pages = bars = ""
    for k, name in labels.items():
        site, c = name.split(" · ")
        ctrl = "group" if c == "refit" else "repeat"
        r = d[site]
        gain = r["gain"][ctrl]
        lo, hi = r["bounds"][ctrl]
        train = "Italy" if site == "US" else "US"
        desc = f"{train} → {site} · {r['people'][1]} people tested<br>95% range {interval([lo, hi])}"
        pages += f'<div class="view {k}"><div><small>{escape(name)}</small><div class="number">{abs(gain):.2f}%</div><p>{"less" if gain > 0 else "more"} squared error</p><p class="ci">{desc}</p></div><div class="plot">{plot(gain, lo, hi)}</div></div>'
    for k, match in [("repeat", "relaxed"), ("regression", "strict")]:
        r = f[match]
        m = r["mae"]
        lo, hi = r["bounds"]["Italy_serial_linked_vs_Italy_serial"]
        gain = r["gains"]["Italy_serial_linked_vs_Italy_serial"]
        bars += f"""<div class="barpage {k}"><div class="pair"><small>Published</small><small>Refit</small><small>+ UK clue</small></div><div class="pair"><strong>{m["paper"]:.2f}</strong><strong>{m["Italy_serial"]:.3f}</strong><strong>{m["Italy_serial_linked"]:.3f}</strong></div><p>Across {r["people"]} people, the UK clue lowered error by {gain:.4f} percentage points. The 95% range ran from {lo:+.4f} to {hi:+.4f}.</p></div>"""
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "css": css + ca,
        "views": pages,
        "inputs": ii,
        "labels": ll,
        "choices": ia,
        "names": la,
        "bars": bars,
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
