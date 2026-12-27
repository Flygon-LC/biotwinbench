"""Static, offline view of the masked forecast audit."""

import argparse
import json
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent
MODEL = {
    "astra": "Astra",
    "neon": "Neon",
    "carbon": "Carbon",
    "opus": "Opus",
    "grok": "Grok",
    "fable": "Fable",
}


def read(name):
    return json.loads((HERE / (name + ".json")).read_text())


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")


def band(x):
    return f"{signed(x[1])} to {signed(x[2])}"


def chart(key, paired, drift, title, note):
    scores = paired["scores"]
    winner = max(MODEL, key=scores.get)
    gap = paired["static_minus"]["best"]
    change = drift["joint_minus"]["group"]
    rows = ""
    for label, v, color in [
        ("Local fit", scores["local"], ""),
        ("Best entry · " + MODEL[winner], scores[winner], "gold"),
        ("Static estimate", scores["static"], "mint"),
        ("Static + mean change", drift["points"]["group"], "mint"),
        ("Joint regression", scores["ridge"], ""),
    ]:
        if not 40 < v < 75:
            raise ValueError("Chart needs a wider axis")
        rows += f'<div class="row {color}"><span>{label}</span><i style="--x:{(v - 40) / 35 * 100:.4f}%"></i><b>{v:.2f}</b></div>'
    return f"""<article class="view {key}"><aside><small>{title}</small><div class="number">{signed(gap[0])}</div>
    <b>Static minus best entry</b><p class="ci">95% range &nbsp; {band(gap)}</p><p>{note}</p></aside>
    <div><div class="axis"><span>40</span><span>50</span><span>60</span><span>70</span></div>{rows}
    <div class="call">Joint regression vs static + mean change<br><b>{signed(change[0])} points</b> &nbsp; {band(change)}</div></div></article>"""


def render():
    p, d, r = [read(x) for x in ["paired", "drift", "results"]]
    w = d["weighted"]["hidden_observed"]
    ii, ll, css = tabs(
        "population",
        {
            "raw": "All four panels",
            "scaled": "Drop trajectory",
            "refit": "Trajectory only",
            "cap": "Lab tests only",
        },
        ".pages",
    )
    ia, la, ca = tabs(
        "history",
        {"repeat": "Earlier reading hidden", "regression": "Earlier reading known"},
        ".bars",
    )
    pages = chart(
        "raw",
        p["all"],
        w["all"],
        "1,150 test records",
        "Even without training on future outcomes, a static estimate beats all six entries. Try dropping the trajectory panel.",
    )
    pages += chart(
        "scaled",
        p["omit"]["trajectory"],
        w["trajectory"],
        "989 test records",
        "The lead reverses. The other three panels cover mobility, lab tests and hospital vital signs.",
    )
    for key, name, title, msg in [
        (
            "refit",
            "trajectory",
            "161 older adults",
            "Grip strength and lean mass are easy to estimate from each other. Fat mass contributes little to the lead.",
        ),
        (
            "cap",
            "systems",
            "55 Stanford participants",
            "A fit from a liver disease cohort transfers poorly to these visits. Both static and joint estimates fall below 50.",
        ),
    ]:
        pages += chart(
            key, p["panels"][name], d["panels"][name]["hidden"]["observed"], title, msg
        )
    bars = ""
    for key, mode, note in [
        (
            "repeat",
            "hidden",
            "The other pressure reading helps when the target reading is hidden. Lipids show a similar pattern. Now restore the earlier reading.",
        ),
        (
            "regression",
            "full",
            "With earlier readings available, no link clears the improvement threshold in both groups. The telomere estimates are close to zero in either setting.",
        ),
    ]:
        cells = ""
        for name, label in [
            ("pressure", "Blood pressure"),
            ("lipids", "Blood lipids"),
            ("telomere", "Telomere ratio"),
        ]:
            cells += f'<div class="pair"><b>{label}</b>'
            for country in ("Nicoya", "Ukraine"):
                result = r[mode][country][name]["vs"]["base"]
                a, b = result["range"]
                cells += f"<div><strong>{signed(result['gain'], 1)}%</strong><span>{signed(a, 1)} to {signed(b, 1)}</span></div>"
            cells += "</div>"
        bars += f'<article class="barpage {key}"><div class="pair"><small>Error reduction</small><b>Nicoya</b><b>Ukraine</b></div>{cells}<p>{note}</p></article>'
    t = (HERE / "layout.html").read_text()
    for k, v in {
        "inputs": ii,
        "labels": ll,
        "css": css + ca,
        "views": pages,
        "other": ia,
        "radio": la,
        "bars": bars,
    }.items():
        t = t.replace("%%" + k + "%%", v)
    return t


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
