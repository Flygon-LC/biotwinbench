"""Render an aggregate-only lineage explorer. No network or JavaScript required."""

import argparse
import json

from .sources import HERE


def render():
    d = json.loads((HERE / "boundary.json").read_text())
    views = []
    names = {
        "neither": "Pool runs and marker groups",
        "run": "Keep runs separate",
        "status": "Keep marker groups separate",
        "both": "Keep runs and marker groups separate",
    }
    for key in ("run", "both", "neither", "status"):
        z = d["labels"][key]
        r = z["all"]
        rows = []
        for label, name in [
            ("vs_mean", "Group average"),
            ("vs_nuisance", "Depth and count"),
            ("vs_similarity", "Nonlinear similarity"),
        ]:
            gain = r[label]["gain"]
            rows.append(
                f'<div class="row"><span>{name}</span><div class="axis"><div class="bar" style="left:{25 + min(0, gain) * 16:.2f}%;width:{abs(gain) * 16:.3f}%"></div></div><b>{gain:+.2f}%</b></div>'
            )
        views.append(f"""<section class="view">
        <div class="caption">{names[key]} · {z["groups"]} groups</div>
        <div class="number">{r["vs_nuisance"]["gain"]:+.2f}%</div>
        <p>Tree gain over regression using sequencing depth and mutation count. It helped in {r["vs_nuisance"]["wins"]} of {r["n"]} donors.</p>
        <div class="legend">Tree gain by comparison</div>
        {"".join(rows)}
        <div class="scale"><span>← Worse</span><span>Better →</span></div>
        </section>""")
    curves = []
    for name in ("cml", "stem"):
        pts = " ".join(
            f"{12 + 16 * i},{129 - 18 * row['gain']:.3f}"
            for i, row in enumerate(d["ideal"][name])
        )
        curves.append(f'<polyline class="{name}" points="{pts}"/>')
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@VIEWS@", "\n".join(views))
        .replace("@CURVES@", "".join(curves))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "demo.html"
    if parser.parse_args().check:
        if dest.read_text() != render():
            raise SystemExit("Explorer changed")
        print("Lineage explorer matched.")
    else:
        dest.write_text(render())
