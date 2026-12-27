"""Render the offline calibration explorer from published aggregates."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def render():
    d = json.loads((HERE / "assay.json").read_text())
    rows = []
    data = []
    labels = {
        "split": "Cutoff at 1",
        "adjusted": "Healthy reference",
        "fixed": "US coefficient",
        "clinical": "Clinical only",
    }
    for key in ("progression", "relapse"):
        data.append(
            [
                [
                    d[key]["scale"][str(i)]["changed"],
                    *[d[key]["scale"][str(i)]["mean"][k] for k in labels],
                ]
                for i in range(90, 111)
            ]
        )
    for i, label in enumerate(labels.values(), 1):
        cells = []
        for panel in data:
            values = [v[i] for v in panel]
            # Fixed vertical scale within each outcome across all four models.
            lo, hi = (0.12, 0.16) if panel is data[0] else (0.24, 0.28)
            trace = " ".join(
                f"{j * 5},{(hi - v) * 28 / (hi - lo):.3f}" for j, v in enumerate(values)
            )
            cells.append(
                f'<td><span class="num">{values[10]:.4f}</span><svg aria-hidden="true" viewBox="-3 -3 106 34"><polyline points="{trace}"/><circle cx="0" cy="0" r="2.7" style="transform:translate(50px,{trace.split()[10].split(",")[1]}px)"/></svg></td>'
            )
        rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    return (
        (HERE / "assay_layout.html")
        .read_text()
        .replace("@ROWS@", "\n".join(rows))
        .replace("@DATA@", json.dumps(data, separators=(",", ":")))
        .replace("@DISAGREE@", str(d["run_disagreements"]))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    dest = HERE / "calibration.html"
    if p.parse_args().check:
        if dest.read_text() != render():
            raise SystemExit("Rebuild calibration.html")
        print("Calibration explorer matched.")
    else:
        dest.write_text(render())
