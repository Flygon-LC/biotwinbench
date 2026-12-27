"""Draw the exact forecast loss curves from aggregates."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def display(v):
    return f"{v:+.2f}%".replace("-", "−")


def render():
    d = json.loads((HERE / "shift.json").read_text())
    parts = [
        '<svg viewBox="0 0 382 312" role="img" aria-label="Point estimates for gains as the strength of the correction increases from zero to one and a half times the original estimate.">'
    ]
    for tick in [4, 2, 0, -2, -4, -6, -8]:
        y = 106 - tick * 20
        color = "#5f7783" if tick == 0 else "#d9e0e2"
        parts.append(
            f'<path d="M48 {y}H360" stroke="{color}"/><text x="38" y="{y + 5}" fill="#42586c" text-anchor="end">{tick}%</text>'
        )
    for j in range(4):
        parts.append(
            f'<text fill="#42586c" x="{48 + j * 104}" y="292" text-anchor="middle">{j / 2:g}×</text>'
        )
    parts.append(
        '<path class="guide" d="M0 16V270" stroke="#78919b" stroke-dasharray="3 4" style="transform:translateX(256px)"/>'
    )
    panels = []
    lines = []
    intervals = []
    for i, (k, label, ink, dash) in enumerate(
        [
            ("us", "US · Same visit", "#006960", ""),
            ("current", "Sweden · Same visit", "#984424", "7 3"),
            ("future", "Sweden · Later visit", "#684590", "2 3"),
        ]
    ):
        a, b = [d[k]["curve"][key] for key in ("linear", "quadratic")]
        v, lo, hi = d[k]["age"]
        if abs(a - b - v) > 1.0e-9:
            raise ValueError("curve inconsistent")
        lines.append([a, b])
        path = f"M48 106 Q204 {106 - 15 * a:.6f} 360 {106 - 30 * a + 45 * b:.6f}"
        parts.append(
            f'<path d="{path}" fill="none" stroke="{ink}" stroke-width="2.8" stroke-dasharray="{dash}"/>'
        )
        mark = [
            'circle r="5"',
            'rect x="-4" y="-4" width="8" height="8"',
            'rect x="-4" y="-4" width="8" height="8" rx="3"',
        ][i]
        parts.append(
            f'<{mark} class="dot" fill="{ink}" stroke="#fff" style="transform:translate(256px,{106 - 20 * v}px)"/>'
        )
        panels.append(
            f'<div class="box"><strong><span class="key" style="color:{ink}"><i></i></span>{label}</strong><div class="num" style="color:{ink}"><span>{display(v)}</span></div><small>{d[k]["n"]:,} people</small></div>'
        )
        intervals.append(
            f"<li>{label} &nbsp; <strong>{display(lo)} to {display(hi)}</strong></li>"
        )
    delta, lo, hi = d["difference"]
    entries = {
        "PLOT": "".join(parts) + "</svg>",
        "KEY": "".join(panels),
        "LINES": json.dumps(lines),
        "INTERVALS": "".join(intervals),
        "DIFF": f"{delta:.2f}",
        "RANGE": f"{lo:.2f} to {hi:.2f}".replace("-", "−"),
        "BEST": f"{d['current']['curve']['best_possible']:.2f}",
        "LATER": f"{d['future']['curve']['best_possible']:.2f}",
    }
    html = (HERE / "layout.html").read_text()
    for label, value in entries.items():
        html = html.replace("@@" + label + "@@", value)
    return html


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
