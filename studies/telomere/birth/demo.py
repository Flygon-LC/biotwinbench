"""Standalone accessible explorer of summary-data identification bounds."""

import argparse
import json
from math import ceil, floor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def chart(data):
    rows = []
    for name, label in [
        ("cord", "Cord blood alone"),
        ("placenta", "Placenta alone"),
        ("mean", "Equal average"),
        ("joint_oracle", "Refitted regression"),
    ]:
        lo, hi = data["r_gain_vs_" + name]
        assert -0.1 <= lo <= hi <= 0.4
        text = (
            f"{floor(lo * 1000) / 1000:+.3f} to {ceil(hi * 1000) / 1000:+.3f}".replace(
                "-", "−"
            ).replace("+0.000", "0.000")
        )
        rows.append(
            f"""<div class="line"><div>{label}<strong>{text}</strong></div><div class="track" aria-hidden="true"><i class="{"cross" if lo <= 0 else ""}" style="left:{20 + 200 * lo:.3f}%;width:{200 * (hi - lo):.3f}%"></i></div></div>"""
        )
    return f"""<section><h2>Difference in correlation</h2><p>Above zero favors the two-tissue score. The bars bound what fits the published summaries under the plotting assumptions. They are not confidence intervals.</p>
<div class="axis"><span>−0.10</span><span>0</span><span>+0.40</span></div>{"".join(rows)}</section>"""


def build():
    data = json.loads((HERE / "results.json").read_text())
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
        .replace("@main@", chart(data["main"]))
        .replace("@grouped@", chart(data["grouped"]))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if parser.parse_args().check:
        if build() != path.read_text():
            raise SystemExit("Birth demo mismatch")
    else:
        path.write_text(build())
