"""Render a self-contained comparison using the replayed aggregate scores."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def switch(heading, items):
    controls = "".join(f'<button type="button">{key}</button>' for key in items)
    body = "".join(f'<div class="layer">{value}</div>' for value in items.values())
    return f'<div class="switcher"><nav aria-label="{heading}">{controls}</nav><div class="stack" aria-live="polite" aria-atomic="true">{body}</div></div>'


def bar(label, value, style="", limit=1.65):
    if not 0 <= value <= limit:
        raise ValueError("Scale")
    return f'<div class="row {style}"><span>{label}</span><div class="rail"><div class="fill" style="--width:{value / limit * 100:.2f}%"></div></div><b>{value:.3f}</b></div>'


def build():
    data = json.loads((ROOT / "results.json").read_text())
    b = data["bounds"]
    grids, comparisons, exact = {}, {}, {}
    for name, key, cols, title in [
        ("Belgium", "belgium", 25, "Healthy adults and children"),
        ("Clinical", "sande", 11, "Telomere disorders"),
    ]:
        d = b["differences"][key]
        p = d["age_neighbors"]
        cells = '<i class="yes"></i>' * p["wins"] + "<i></i>" * (p["pairs"] - p["wins"])
        grids[name] = f"""<div><h3>{title} · {d["n"]}</h3>
<div class="num">{p["wins"]} / {p["pairs"]}</div><p>pairs favored the correct match.</p>
<p class="note">Changing the order of rows tied on age gives {p["tie_order_wins"][0]}–{p["tie_order_wins"][1]} wins.</p></div>
<div aria-hidden="true" class="matrix" style="--cols:{cols}">{cells}</div>"""
        gain = d["full"]
        left, right = gain["interval"]
        comparisons[name] = f"""<div class="kpi">{gain["gain"]:.1f}% lower error</div>
<p class="note">95% range for the reduction, {left:+.1f}% to {right:+.1f}%. Centered error in kb.</p>
{bar("Age curve", d["age_minimum"])}{bar("Full link", gain["centered"], "good")}
<p class="note">Both reference fits contribute equally. A negative reduction would mean higher error.</p>"""
        t = b["equal_age"][key]
        tally = t["exact"]
        region = t["scores"]["full"]["interval"]
        tie = " One pair tied." if t["ties"] else ""
        exact[name] = f"""<div class="kpi">{t["ordered"]} of {t["pairs"]} agree</div>
<p class="note">{t["n"]} people at {t["ages"]} distinct ages.{tie} Errors in predicted gaps, in kb.</p>
{bar("Age alone", t["age_rmse"])}{bar("Half link", t["scores"]["half"]["rmse"], "good")}{bar("Full link", t["scores"]["full"]["rmse"], "good" if t["scores"]["full"]["gain"] > 0 else "bad")}
<p class="note">Full link error reduction {t["scores"]["full"]["gain"]:+.1f}% (95% range {region[0]:+.1f}% to {region[1]:+.1f}%).</p>
<p class="note">Of {tally["assignments"]:,} assignments, {tally["as_good"]:,} did at least as well as the observed matches.</p>"""
    strength = {}
    for w, label in [(0.5, "Half link"), (0, "Age model"), (1, "Full link")]:
        lines = "<h3>Prediction error in kb</h3>"
        for key, title in [
            ("belgium", "Belgium · 491"),
            ("sande", "Clinical · 66"),
            ("merged", "RUNX1 · 40"),
            ("dc", "DC · 12"),
        ]:
            a, u, v = b[key]["curves"]["mean"]["mse"]
            value = (a + w * u + w * w * v) ** 0.5
            lines += bar(
                title, value, ("" if not w else ("good" if value**2 < a else "bad"))
            )
        strength[label] = lines
    html = (ROOT / "template.html").read_text()
    for tag, heading, items in [
        ("MATCH", "Choose participants", grids),
        ("WEIGHTS", "Choose link strength", strength),
        ("BOUND", "Compare to age", comparisons),
        ("TIES", "Choose equal-age study", exact),
    ]:
        html = html.replace("@@" + tag + "@@", switch(heading, items))
    if "@@" in html:
        raise ValueError("Unbound panel")
    return html


def check():
    if build() != (ROOT / "demo.html").read_text():
        raise ValueError("Refresh the explorer")


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(build())
    check()
