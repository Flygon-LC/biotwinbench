"""Render a self-contained comparison with both scenarios visible without script."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def swap(values):
    return "".join(
        f'<span class="{"shown" if j == 0 else ""}" aria-hidden="{str(bool(j)).lower()}">{v}</span>'
        for j, v in enumerate(values)
    )


def render():
    result = json.loads((ROOT / "robust.json").read_text())
    html = (ROOT / "layout.html").read_text()
    g = json.loads((ROOT / "genes.json").read_text())["rows"]
    short = sorted(g, key=lambda k: g[k]["blood"][0])
    lung = sorted(g, key=lambda k: -g[k]["lung"][0])
    if (
        len(g) != 10
        or len({g[k]["lung"][0] for k in lung}) != 10
        or len({g[k]["blood"][0] for k in short}) != 10
    ):
        raise ValueError("Check ranks")
    lines = []
    for i, gene in enumerate(short):
        j = lung.index(gene)
        lo = 100 * min(i, j) / 9
        span = 100 * abs(i - j) / 9
        lines.append(
            f'<div class="trace"><b>{gene}</b><div class="slope" aria-hidden="true"><i style="left:{lo:.3f}%;width:{span:.3f}%"></i><em style="left:{100 * i / 9:.3f}%"></em><strong style="left:{100 * j / 9:.3f}%"></strong></div><span>{i + 1} / {j + 1}</span></div>'
        )
    data = []
    panels = []
    rows = []
    for country, label, color in [
        ("US", "UK → US", "mint"),
        ("UK", "US → UK", "peach"),
    ]:
        moves = []
        scores = []
        ranges = []
        for mode in ["all", "without"]:
            a = result[country][mode]["paired"]["control"]
            lo, hi = a["interval"]
            gain = a["gain"]
            if lo < -20 or hi > 80 or not -20 < gain < 80:
                raise ValueError("Adjust axis")
            moves.append(
                [
                    f"translateX({(lo + hi) / 2 - 30:.5f}%) scaleX({(hi - lo) / 100:.8f})",
                    f"translateX({gain - 30:.5f}%)",
                ]
            )
            scores.append(f"{gain:.1f}%")
            ranges.append(f"{lo:.1f}% to {hi:.1f}%".replace("-", "−"))
        data.append(moves)
        panels.append(
            f'<div class="unit"><div class="pair"><div class="name"><b>{label}</b><span>{country} target</span></div><div style="color:var(--{color})" class="swap score">{swap(scores)}</div></div><div class="plot"><div class="rail" aria-hidden="true" style="color:var(--{color})"><i class="bar" style="transform:{moves[0][0]}"></i><i class="point" style="transform:{moves[0][1]}"></i></div></div><div class="swap mono">{swap(ranges)}</div></div>'
        )
    for label, mode, k in [
        ("All diagnoses vs controls", "all", "control"),
        ("Without fibrosis vs controls", "without", "control"),
        ("All vs borrowing for fibrosis alone", "all", "lung_only"),
        ("All vs copying all odds ratios", "all", "direct"),
    ]:
        nums = "".join(
            f"<td>{result[d][mode]['paired'][k]['gain']:.1f}%</td>".replace("-", "−")
            for d in ("US", "UK")
        )
        rows.append(f"<tr><td>{label}</td>{nums}</tr>")
    return (
        html.replace("%%panels%%", "".join(panels))
        .replace("%%genes%%", "".join(lines))
        .replace("%%rows%%", "".join(rows))
        .replace("%%data%%", json.dumps(data))
    )


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(render())
