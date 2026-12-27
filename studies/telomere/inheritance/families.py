"""Build a script-free view of the trio transfer and selection checks."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
OPTIONS = [
    (
        "primary",
        "71 families",
        "Everyone with reported ages",
        "Three families account for 37% of the Dutch rule’s squared error. The age-only gap is clear. The two-parent methods are close.",
    ),
    (
        "selected",
        "68 families",
        "After the original exclusions",
        "The researchers left out three unusual parent–child differences when fitting their regression. All methods here use the selected 68 families.",
    ),
    (
        "excluded",
        "Three excluded",
        "The three unusual cases",
        "These three outcomes were used to define the group. The forecasts come from the full 71-family test. This is a check on failures, with no separate training on these three.",
    ),
    (
        "no_age",
        "All 75",
        "What if ages are missing?",
        "Four families lacked ages. Here every method uses lengths alone. We drop all three age terms from the Dutch rule.",
    ),
]


def panel(data, name, title, note):
    nums = (
        data["primary"]["excluded_group_rmse_bp"]
        if name == "excluded"
        else data[name]["rmse_bp"]
    )
    labels = [
        ("age", "Ages only"),
        ("mother", "Mother"),
        ("father", "Father"),
        ("both", "Both, refitted"),
        ("dutch", "Dutch rule"),
        ("symmetric", "Equal weights"),
    ]
    if name == "no_age":
        labels[0] = ("mean", "Mean only")
    rows = ""
    for k, label in labels:
        x = nums[k]
        rows += f'<div class="row {k}"><span>{label}</span><div><i style="transform:scaleX({x / 2800:.5f})"></i></div><b>{x:,.0f}</b></div>'
    return f"""<section class="view {name}"><h2>{title}</h2><p>{note}</p>
    <small>Root mean squared error · Base pairs</small>
    <div class="chart">{rows}</div><div class="axis"><span>0</span><span>1,400</span><span>2,800</span></div></section>"""


def build():
    data = json.loads((HERE / "trios.json").read_text())
    html = (HERE / "family_layout.html").read_text()
    fields = {"inputs": "", "labels": "", "panels": "", "css": ""}
    for key, label, title, note in OPTIONS:
        fields["inputs"] += (
            f'<input type="radio" id="{key}" name="comparison"{" checked" if key == "primary" else ""}>'
        )
        fields["labels"] += f'<label for="{key}">{label}</label>'
        fields["panels"] += panel(data, key, title, note)
        fields[
            "css"
        ] += f"""#{key}:checked~.pages .{key}{{opacity:1;visibility:visible;transition-delay:0s}}
        #{key}:checked~.tabs [for={key}]::before{{opacity:1}}
        #{key}:focus-visible~.tabs [for={key}]{{outline:2px solid #093249;outline-offset:3px}}"""
    for k, v in fields.items():
        html = html.replace("%%" + k + "%%", v)
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "families.html"
    if parser.parse_args().check:
        if dest.read_text() != build():
            raise SystemExit("Family demo changed")
        print("Family demo matches.")
    else:
        dest.write_text(build())
