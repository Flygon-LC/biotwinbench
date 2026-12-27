"""Render the full sensitivity curves as an offline, script-free comparison."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
MODES = [
    (
        "external",
        "Original rule",
        "Use the weight learned in two other studies. At 100%, ignore the parent’s rank when both carry the variant.",
        "Even the best adjustment in this class leaves Family 2 behind regression.",
    ),
    (
        "both",
        "Both relatives",
        "Start from ordinary regression. Move toward two fits, one for pairs where both carry the variant and one for the rest.",
        "Only small adjustments help every family. The weakest family can gain at most 0.065%.",
    ),
    (
        "parent_carrier",
        "Parent only",
        "Start from ordinary regression. Move toward two fits based only on whether the parent carries the variant.",
        "This misses the difference between siblings in Family 3. No positive adjustment helps all three families.",
    ),
    (
        "maternal",
        "Parent sex",
        "Start from ordinary regression. Move toward separate fits for mothers and fathers, ignoring variant status.",
        "Small gains in all three families also occur with this comparison. The pattern is hard to attribute to POT1 alone.",
    ),
]


def panel(name, label, desc, note, stats):
    lines = []
    legend = []
    for i, ((a, b, c, base), end) in enumerate(
        zip(stats["abc_control"], stats["end"]["family_pct"]), 1
    ):
        points = []
        for j in range(101):
            x = j / 100
            y = 100 * (1 - (c + x * (b + a * x)) / base)
            if not -10 < y < 15:
                raise ValueError("Outside chart")
            points.append(f"{36 + 282 * x:.2f},{91 - y * 5.2:.2f}")
        lines.append(f'<polyline class="f{i}" points="{" ".join(points)}"/>')
        legend.append(
            f'<div class="f{i}"><span>Family {i}</span><strong>{end:+.2f}%</strong></div>'
        )
    grid = "".join(
        f'<path d="M36 {91 - y * 5.2}h282"/><text x="31" y="{95 - y * 5.2}" text-anchor="end">{y}%</text>'
        for y in range(-10, 16, 5)
    )
    return f"""<section class="view {name}"><h2>{label}</h2><p>{desc}</p>
    <div class="chart"><div><small>Reduction in squared rank error</small>
    <svg viewBox="0 0 328 170" role="img" aria-label="Three family results as the adjustment grows. {note}">{grid}
    <path class="zero" d="M36 91h282"/>{"".join(lines)}
    <text x="36" y="160">0%</text><text x="177" y="160" text-anchor="middle">50%</text><text x="318" y="160" text-anchor="end">100%</text></svg>
    <small>Size of adjustment →</small></div>
    <aside><small>At full adjustment</small><div class="key">{"".join(legend)}</div><p>Overall <b>{stats["end"]["overall_pct"]:+.2f}%</b></p></aside></div>
    <p class="take">{note}</p></section>"""


def build():
    data = json.loads((HERE / "weights.json").read_text())["full"]
    html = (HERE / "order_layout.html").read_text()
    fields = {"inputs": "", "labels": "", "panels": "", "css": ""}
    for name, label, desc, note in MODES:
        fields["inputs"] += (
            f'<input type="radio" id="{name}" name="comparison"{" checked" if name == "external" else ""}>'
        )
        fields["labels"] += f'<label for="{name}">{label}</label>'
        fields["panels"] += panel(name, label, desc, note, data[name])
        fields[
            "css"
        ] += f"""#{name}:checked~.pages .{name}{{opacity:1;visibility:visible;transition-delay:0s}}
        #{name}:checked~.tabs [for={name}]::before{{opacity:1}}
        #{name}:focus-visible~.tabs [for={name}]{{outline:2px solid #093249;outline-offset:3px}}"""
    for k, v in fields.items():
        html = html.replace("%%" + k + "%%", v)
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "explorer.html"
    if parser.parse_args().check:
        if dest.read_text() != build():
            raise SystemExit("Explorer changed")
        print("Explorer matches.")
    else:
        dest.write_text(build())
