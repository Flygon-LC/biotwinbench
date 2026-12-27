"""Build the offline threshold explorer from the audited aggregate curve."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render():
    cert, curve, main, fit = [
        json.loads((HERE / (name + ".json")).read_text())
        for name in ("limit", "curve", "results", "oracle")
    ]
    rows = ""
    for k, title in [
        ("near", "Earlier stage"),
        ("far", "Final stage"),
        ("donors", "Six donor pairs"),
        ("repeat", "Repeat sample"),
    ]:
        v = cert[k]

        def mean(field, records=v["records"]):
            return 100 * sum(d[field] for d in records) / len(records)

        rows += f"<tr><td>{title}</td><td>{mean('observed'):.2f}</td><td>{mean('ceiling'):.2f}</td><td>{100 * v['gap']:+.2f}</td></tr>"
    r = cert["far"]["records"][0]
    top = 100 * r["ceiling"]
    later = 100 * r["observed"]
    path = "M" + " L".join(
        f"{x / 20:.3f},{(40 - y) * 200 / 46:.4f}"
        for x, y in zip(curve["ticks"], curve["gap"], strict=True)
    )
    points = curve["gap"][curve["ticks"].index(1000)]
    data = {
        "later": f"{later:.2f}",
        "peak": f"{top:.2f}",
        "fit": f"{100 * fit['far'][0]:.2f}",
        "control": f"{100 * fit['repeat'][0]:.2f}",
        "initial": f"{points:.2f}",
        "path": path,
        "y": f"{(40 - later) * 100 / 46:.5f}%",
        "m": f"{(40 - top) * 100 / 46:.5f}%",
        "start": f"5%,{(40 - points) * 100 / 46:.5f}%",
        "table": rows,
        "margin": f"{100 * r['gap']:.2f}",
        "best": f"{curve['best']:,}",
        "repeat": f"{main['main']['paired']['repeat']['gain']:.1f}%",
        "data": json.dumps(curve, separators=(",", ":")),
    }
    html = (HERE / "layout.html").read_text()
    for name, val in data.items():
        html = html.replace("%%" + name + "%%", val)
    return html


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
