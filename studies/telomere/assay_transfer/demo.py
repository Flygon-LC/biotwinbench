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


def render():
    a = json.loads((HERE / "results.json").read_text())
    s = json.loads((HERE / "specificity.json").read_text())
    g = a["to_glioma"]
    n = a["to_neuroblastoma"]
    tags = {
        "raw": "Glioma · add ratio",
        "scaled": "Neuroblastoma · add ratio",
        "refit": "Glioma · add ATRX",
        "cap": "Neuroblastoma · add ATRX",
    }
    ii, ll, css = tabs("chapter", tags, ".pages")
    ia, la, ca = tabs(
        "contrast",
        {"repeat": "Brier error ↓", "regression": "Ranking (AUC) ↑"},
        ".bars",
    )
    pages = ""
    for key, rec, base, title in [
        ("raw", g, "atrx", "Glioma"),
        ("scaled", n, "atrx", "Neuroblastoma"),
        ("refit", g, "ratio", "Glioma"),
        ("cap", n, "ratio", "Neuroblastoma"),
    ]:
        err = rec["scores"]
        gain = rec["gain"][base]
        plot = '<svg role="img" aria-label="Mean squared probability error" viewBox="0 0 348 225">'
        for j, (k, label) in enumerate(
            [
                ("prevalence", "Training positive rate"),
                ("atrx", "ATRX alone"),
                ("ratio", "Telomere ratio alone"),
                ("both", "Both together"),
            ]
        ):
            color = "#ffd28d" if k == base else "#a2e5cd" if k == "both" else "#98aeb0"
            val = err[k]["brier"]
            y = 20 + 50 * j
            plot += f'<text x="2" y="{y}" fill="#fffdf6">{escape(label)}</text><text x="345" y="{y}" text-anchor="end" fill="{color}">{val:.4f}</text><rect x="2" y="{y + 7}" width="{val * 1360:.2f}" height="10" rx="3" fill="{color}"/>'
        plot += '<path stroke="#90adaa" d="M2 203H342"/><text x="2" y="221">0</text><text x="173" y="221" text-anchor="middle">← Lower error</text><text text-anchor="end" x="344" y="221">0.25</text></svg>'
        direction = "less" if gain > 0 else "more"
        name = "ATRX" if base == "atrx" else "the ratio"
        pages += f'<div class="view {key}"><div><small>{title} · {rec["test"]} samples</small><div class="number">{pct(abs(gain))}</div><p>{direction} error using both readings compared with {name} alone.</p><p class="ci">95% range for error reduction<br>{interval(rec["gain_ranges"][base])}</p></div><div class="plot">{plot}</div></div>'
    bars = ""
    for key, metric, note in [
        (
            "repeat",
            "brier",
            "The cutoff beat the combined model in glioma. The order flipped in neuroblastoma. Neither gap was conclusive.",
        ),
        (
            "regression",
            "auc",
            "AUC measures how often the model ranks a positive sample above a negative one, with half credit for ties. The cutoff can only produce two ranks.",
        ),
    ]:
        bars += f'<div class="barpage {key}"><div class="pair"><small>Model</small><small>Glioma</small><small>Neuro<wbr>blastoma</small></div>'
        for k, label in [
            ("learned", "Cutoff"),
            ("ratio", "Ratio only"),
            ("both", "Both"),
        ]:
            bars += f'<div class="pair"><b>{label}</b><strong>{g["scores"][k][metric]:.3f}</strong><strong>{n["scores"][k][metric]:.3f}</strong></div>'
        bars += f"<p>{note}</p></div>"
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "css": css + ca,
        "views": pages,
        "inputs": ii,
        "labels": ll,
        "choices": ia,
        "names": la,
        "bars": bars,
        "miss": str(s["microscopy"]["disagreements"]["both"]),
        "other": str(s["microscopy"]["disagreements"]["cca"]),
        "gain": pct(s["internal"]["gain"]["plus"]),
        "limits": interval(s["internal"]["ranges"]["plus"]),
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
