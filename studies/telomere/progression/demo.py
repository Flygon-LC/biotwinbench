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


def interval(a, fmt):
    return " to ".join(format(v, fmt).replace("-", "−") for v in a)


def render():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    s = read("assay")["paper"]
    a = read("results")["main"]
    b = read("bridge")["main"]
    r = read("followup")["main"]
    tags = {"raw": "All panels", "scaled": "Glioma", "refit": "Bladder", "cap": "Lung"}
    ii, ll, css = tabs("chapter", tags, ".pages")
    ia, la, ca = tabs(
        "contrast",
        {"repeat": "Clinical + genomic", "regression": "Clinical alone"},
        ".bars",
    )
    pages = ""
    for key, h, n in zip(
        tags, ["average", "glioma", "bladder", "lung"], [54, 28, 11, 15], strict=True
    ):
        err = s["mse"][h]
        gain = 100 * (1 - err["linked"] / err["extend"])
        plot = '<svg role="img" aria-label="Mean squared rank error" viewBox="0 0 348 225">'
        for j, (k, label, color) in enumerate(
            [
                ("none", "Same rank for all", "#98aeb0"),
                ("rna", "TERT RNA", "#98aeb0"),
                ("extend", "EXTEND score", "#ffd28d"),
                ("linked", "Both readings", "#94e5c7"),
            ]
        ):
            y = 20 + 50 * j
            plot += f'<text x="2" y="{y}" fill="#fffdf6">{escape(label)}</text><text x="345" y="{y}" text-anchor="end" fill="{color}">{err[k]:.4f}</text><rect x="2" y="{y + 7}" width="{err[k] * 3400:.2f}" height="10" rx="3" fill="{color}"/>'
        plot += '<path stroke="#90adaa" d="M2 203H342"/><text x="2" y="221">0</text><text x="173" y="221" text-anchor="middle">← Lower error</text><text text-anchor="end" x="344" y="221">0.10</text></svg>'
        direction = "less" if gain > 0 else "more"
        pages += f'<div class="view {key}"><div><small>{tags[key]} · {n} samples</small><div class="number">{pct(abs(gain))}</div><p>{direction} error using both readings compared with EXTEND alone.</p></div><div class="plot">{plot}</div></div>'
    bars = ""
    for key, ref, note in [
        (
            "repeat",
            "control",
            "Adding RNA and its interaction with damage looks promising here. The 95% ranges for both changes cross zero.",
        ),
        (
            "regression",
            "clinical",
            "Clinical information alone gave more accurate forecasts than either linked model.",
        ),
    ]:
        bars += f'<div class="barpage {key}"><div class="pair"><small>Forecast</small><small>Error reduction</small><small>Events</small></div>'
        for rec, k, label in [
            (a, "linked", "Year 1 to 3"),
            (b, "activity_damage", "Day 180 to year 2"),
        ]:
            g = 100 * (1 - rec["scores"][k]["brier"] / rec["scores"][ref]["brier"])
            bars += f'<div class="pair"><b>{label}</b><strong>{pct(g)}</strong><span>{rec["events"]} of {rec["n"]}</span></div>'
        bars += f"<p>{note}</p></div>"
    risk = ""
    for k, label in [
        ("clinical", "Clinical"),
        ("control", "Clinical + genomic"),
        ("activity", "Add enzyme estimate"),
        ("activity_damage", "Also add interaction"),
    ]:
        val = format(r["loss"][k], ".4f").replace("-", "−")
        risk += f'<div class="pair"><b>{label}</b><strong>{val}</strong><span>{pct(100 * r["concordance"][k])}</span></div>'
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "css": css + ca,
        "views": pages,
        "inputs": ii,
        "labels": ll,
        "choices": ia,
        "names": la,
        "bars": bars,
        "range": interval(s["ranges"]["extend"], ".1f").replace(" to ", "% to ") + "%",
        "risk": risk,
        "gain": format(r["gain"]["control"], ".4f").replace("-", "−"),
        "limits": interval(r["uncertainty"]["ranges"]["control"], ".4f"),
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
