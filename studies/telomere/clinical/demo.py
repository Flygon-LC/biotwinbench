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


def plot(rows):
    out = '<div class="plot"><svg role="img" aria-label="Mean squared probability error by model" viewBox="0 0 348 238">'
    for index, (name, r) in enumerate(rows):
        y = index * 49 + 22
        color = ("#98aeb0", "#98aeb0", "#ffd28d", "#94e5c7")[index]
        width = r * 865
        if not 0 < width < 345:
            raise ValueError("Invalid plot")
        out += f'<text x="2" y="{y}" fill="#fffdf6">{escape(name)}</text><text x="345" y="{y}" fill="{color}" text-anchor="end">{r:.3f}</text><rect rx="3" x="2" y="{y + 7}" width="{width:.2f}" height="10" fill="{color}"/>'
    out += '<path stroke="#90adaa" d="M2 202H305"/><text x="2" y="223">0</text><text x="305" y="223" text-anchor="end">0.35</text><text x="153" y="223" text-anchor="middle" fill="#94e5c7">← Lower error</text></svg></div>'
    return out


def render():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    a = read("results")
    r = read("relapse")
    s = read("rna")
    t = read("landmark")
    ii, ll, css = tabs(
        "chapter",
        {
            "raw": "At diagnosis",
            "scaled": "At relapse",
            "refit": "Five years later",
            "cap": "Try TERT RNA",
        },
        ".pages",
    )
    ia, la, ca = tabs(
        "contrast",
        {"repeat": "Add event history", "regression": "Then add markers"},
        ".bars",
    )
    pages = ""
    for key, label, record, interval, note in [
        (
            "raw",
            "Diagnostic samples",
            r["diagnosis"],
            r["diagnosis"]["refit"]["base"],
            "A model trained on US tumors predicted C-circle tests in a European study. The comparison included clinical risk, MYCN and ATRX. Both assays used the same tumor.",
        ),
        (
            "scaled",
            "Relapse samples",
            r["main"],
            r["main"]["refit"]["base"],
            "The same US rule met a group with more positive tests at relapse. It beat the clinical comparison. Using telomere content alone gave lower error still.",
        ),
        (
            "refit",
            "Five-year mortality",
            a["death5"]["main"],
            r["mortality"]["base"],
            "We switched to a later outcome in the European study. Adding both telomere readings made the forecast slightly worse. We excluded patients with insufficient follow-up.",
        ),
        (
            "cap",
            "Five-year mortality",
            s["COG"]["main"],
            r["rna_cog"]["base"],
            "Trained on SEQC, tested on US cases. TERT RNA is an indirect marker of telomerase. The gain was uncertain when we repeated model fitting.",
        ),
    ]:
        if key == "cap":
            scores = record
            rows = [
                ("SEQC clinical", s["validation"]["main"]["base"]["brier"]),
                ("SEQC + RNA", s["validation"]["main"]["linked"]["brier"]),
                ("US clinical", scores["base"]["brier"]),
                ("US + RNA", scores["linked"]["brier"]),
            ]
        else:
            scores = record["scores"]
            if key == "refit":
                rows = [
                    ("Add C-circles alone", scores["circle"]["brier"]),
                    ("Add content alone", scores["length"]["brier"]),
                ]
            else:
                rows = [
                    ("Published ratio cutoff", record["threshold"]["brier"]),
                    ("Content alone", scores["length"]["brier"]),
                ]
            rows.extend(
                [
                    ("Clinical + genetics", scores["base"]["brier"]),
                    (
                        "Also include "
                        + ("both tests" if key == "refit" else "content"),
                        scores["linked"]["brier"],
                    ),
                ]
            )
        gain = interval["gain"]
        lo, hi = interval["range"]
        pages += f'<article class="view {key}"><aside><small>{label} · {record["test"]}</small><div class="number">{pct(abs(gain))}</div><b>{"Lower" if gain > 0 else "Higher"} probability error</b><p class="ci">95% range for reduction<br>{pct(lo)} to {pct(hi)}</p><p>{note}</p></aside>{plot(rows)}</article>'
    bars = ""
    for key, model, var, note in [
        (
            "repeat",
            "state vs base",
            "history",
            "Prior events helped in both SEQC transfers. The same update increased error when we trained on US cases and tested in Europe.",
        ),
        (
            "regression",
            "full vs state",
            "markers",
            "No transfer showed a clear gain from adding the markers after event history. All four ranges include zero.",
        ),
    ]:
        body = ""
        for group, label in [
            ("SEQC to validation", "SEQC validation"),
            ("SEQC to COG", "SEQC → US"),
            ("COG to Europe", "US → Europe"),
            ("Europe to COG", "Europe → US"),
        ]:
            data = t[group]["3"]
            lo, hi = data["refits"][var]
            body += f'<div class="pair"><b>{label}</b><span>{data["n_test"]}</span><div><strong>{pct(data["improvement"][model]["gain"])}</strong><span>{pct(lo)} to {pct(hi)}</span></div></div>'
        bars += f'<article class="barpage {key}"><div class="pair"><small>Transfer</small><b>People</b><b>Error reduction</b></div>{body}<p>{note}</p></article>'
    subset = read("overlap")["GSE211653"]
    joint = read("routes")["main"]["scores"]
    rows = '<div class="pair"><small>Inputs</small><b>Error</b><b>Reduction</b></div>'
    for model, label in [
        ("clinical", "Clinical"),
        ("content", "+ Content"),
        ("rna", "+ TERT RNA"),
        ("routes", "+ Joint rule"),
    ]:
        error = joint[model]["brier"]
        change = (
            pct(100 * (1 - error / joint["clinical"]["brier"]))
            if model != "clinical"
            else "—"
        )
        rows += f'<div class="pair"><b>{label}</b><span>{error:.4f}</span><strong>{change}</strong></div>'
    layout = (HERE / "layout.html").read_text()
    true = r["main"]["event_rate"]
    for k, v in {
        "delta": format(read("cutoff")["diagnosis"]["cutoff_minus_linked"], ".4f"),
        "combined": rows,
        "outside": str(subset["known"]),
        "subset": pct(subset["clinical"]["gain"]),
        "lower": pct(subset["clinical"]["gain_range"][0]),
        "upper": pct(subset["clinical"]["gain_range"][1]),
        "css": css + ca,
        "inputs": ii,
        "labels": ll,
        "views": pages,
        "radio": la,
        "other": ia,
        "bars": bars,
        "cycle": pct(s["cycle"]["comparison"]["gain"]),
        "count": str(s["validation"]["main"]["as_good"]),
        "pred": pct(100 * (true - r["main"]["scores"]["linked"]["gap"])),
        "observed": pct(100 * true),
    }.items():
        layout = layout.replace("%%" + k + "%%", v)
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
