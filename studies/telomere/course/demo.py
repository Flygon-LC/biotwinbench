"""Render annual errors and order checks without any individual data."""

import argparse
import json

from .evaluate import HERE


def bar(v):
    if abs(v) > 0.04:
        raise ValueError("Check chart range")
    point = 1250 * v
    val = f"{v:+.4f}".replace("-", "−")
    kind = "loss" if v < 0 else "gain"
    return f'<div class="track {kind}"><i aria-hidden="true" style="--start:{50 + min(0, point):.3f}%;--len:{abs(point):.3f}%"></i><strong>{val}</strong></div>'


def panel(annual, comparator, order, text):
    rows = []
    for yr in map(str, range(3, 11)):
        rows.append(f"<span>{yr}</span>")
        for name in ("progression", "relapse"):
            v = annual[name]["rows"][yr]["error"]
            rows.append(bar(v[comparator] - v["fixed"]))
    return f'<div class="view {order}"><div class="legend"><span>Year</span><span>Progression</span><span>Relapse</span></div><div class="bars">{"".join(rows)}</div><p class="guide">{text}</p></div>'


def build():
    r = json.loads((HERE / "course.json").read_text())
    a = json.loads((HERE / "risk.json").read_text())
    gap = r["paired"]["120"]
    panels = panel(
        r["yearly"],
        "clinical",
        "first",
        "Against clinical history alone, the two outcomes move in opposite directions at all eight horizons.",
    )
    panels += panel(
        r["yearly"],
        "split",
        "second",
        "With the study’s telomere cutoff added to clinical history, the US rule loses on progression at seven of eight horizons.",
    )
    table = "<table><thead><tr><th>Model</th><th>Progression</th><th>Relapse</th></tr></thead><tbody>"
    for k, lab in [
        ("clinical", "Clinical history"),
        ("fixed", "History + US rule"),
        ("free", "History + local fit"),
        ("split", "History + cutoff"),
    ]:
        attr = ' class="current"' if k == "fixed" else ""
        table += f'<tr{attr}><th scope="row">{lab}</th>'
        for name in ("progression", "relapse"):
            table += f"<td>{a[name]['main'][k]['correct']:.1%}</td>"
        table += "</tr>"
    style = (
        (HERE.parent / "tissues/template.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@style@", style)
        .replace("@panels@", panels)
        .replace("@table@", table + "</tbody></table>")
        .replace("@delta@", f"{gap['contrast']:.3f}")
        .replace("@interval@", " to ".join(f"{x:.3f}" for x in gap["refit"]))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    out = HERE / "demo.html"
    if p.parse_args().check:
        if out.read_text() != build():
            raise SystemExit("Course demo mismatch")
        print("Course demo matched.")
    else:
        out.write_text(build())
