"""Build a no-script comparison from aggregate scores only."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def plot(label, values):
    v, lo, hi = values
    if not -20 < lo < v < hi < 50:
        raise ValueError("Update the axis")
    kind = "cross" if lo <= 0 <= hi else ""
    return f"""<div class="measure {kind}"><div class="line"><span>{label}</span><strong>{v:+.2f}%</strong></div>
    <div class="rail" aria-hidden="true"><span class="interval" style="left:{(lo + 20) / 0.7:.5f}%;width:{(hi - lo) / 0.7:.5f}%;--dot:{100 * (v - lo) / (hi - lo):.5f}%"></span></div>
    <span class="legend">95% range {lo:+.2f}% to {hi:+.2f}%</span></div>"""


def card(k, d):
    cname, place, material, detail = (
        (
            "china",
            "US",
            "Maternal and cord blood",
            "Using maternal mitochondrial DNA in place of maternal telomere length gave higher error.",
        )
        if k == "cn"
        else (
            "america",
            "China",
            "Family DNA sequencing",
            "Using both parents’ readings gave lower average error than the transferred rule. The difference was uncertain.",
        )
    )
    e = d[k]["rank"]
    rows = "".join(
        plot(label, e["imported_vs"][key])
        for label, key in [
            ("Compared with ages alone", "age"),
            ("Compared with a local maternal fit", "local"),
            ("Compared with a curved maternal fit", "quadratic"),
        ]
    )
    return f"""<article class="card {cname}"><p class="caption">{material} · Family coefficient from {place if place == "China" else "the US"} · {e["beta"]:.3f}</p>
    <div class="board"><div class="tag">Reduction in prediction error</div>
    <div class="chart">{rows}<div class="axis"><span>−20%</span><i>0</i><span>+50%</span></div></div>
    <p class="note">{detail}</p></div></article>"""


def render():
    family, units, balance = [
        json.loads((HERE / (k + ".json")).read_text())
        for k in ("family", "units", "balance")
    ]
    panels = ""
    for key, title, unit, p in [
        ("cn", "China", "relative units", 3),
        ("us", "United States", "base pairs", 0),
    ]:
        e = units[key]["mae"]["loss"]
        panels += f"""<p><b>{title}</b><br>Ages alone · {e["age"]:.{p}f} {unit}<br>Transferred · {e["imported"]:.{p}f} {unit}<br>Local fit · {e["local"]:.{p}f} {unit}</p>"""
    checks = ""
    for key, title in [("leukocyte", "White cells"), ("plasma", "Cell-free DNA")]:
        e = balance[key]["rank"]
        v, lo, hi = e["fixed"]["match_vs_opposite"]
        checks += f"""<p><b>{v:.2f}% · {title}</b><br>{e["n"]} samples · 95% range {lo:.2f}–{hi:.2f}%</p>"""
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("%%cards%%", "".join(card(k, family) for k in ("cn", "us")))
        .replace("%%raw%%", f"{-family['cn']['raw']['imported_vs']['age'][0]:.0f}")
        .replace("%%units%%", panels)
        .replace("%%balance%%", checks)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if p.parse_args().check:
        if path.read_text() != render():
            raise ValueError("stale demo")
        print("Verified demo")
    else:
        path.write_text(render())
