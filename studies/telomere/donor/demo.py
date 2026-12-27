"""Build a self-contained aggregate-only comparison."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def fmt(value):
    return f"{value:+.2f}".replace("-", "−")


def render():
    data = json.loads((HERE / "results.json").read_text())
    views = []
    rows = []
    for k, label in [("rfs", "Relapse-free"), ("os", "Overall")]:
        for h, period in [("two", "2 years"), ("one", "1 year")]:
            item = data[k][h]
            chart = item["sensitivity"]
            (s0, s1), (l0, l1) = chart["counts"]
            height, width = s1 - s0 + 1, l1 - l0 + 1
            status = "alive" if k == "os" else "alive without relapse"
            view = f'<article class="case"><div class="eyebrow">{label} survival · {period}</div><div class="pair">'
            for name, values in [
                ("Original mix", chart["all_gains"]),
                ("New centers’ mix", item["mix"]["brier"]),
            ]:
                scores = [v for row in reversed(values) for v in row]
                if len(scores) != height * width or any(v == 0 for v in scores):
                    raise ValueError("Unexpected counts or ties")
                wins = sum(v > 0 for v in scores)
                view += f'<div><div class="line"><h3>{name}</h3><b aria-label="Telomere wins {wins} of {len(scores)}">{wins} / {len(scores)}</b></div>'
                view += f'<div aria-hidden="true" class="grid" style="grid-template-columns:repeat({width},1fr)">'
                view += "".join(
                    f'<i data-score="{fmt(v)}" class="{"win" if v > 0 else "lost"}"></i>'
                    for v in scores
                )
                view += f'</div><div class="axis"><span>{l0}</span><span>Long group →</span><span>{l1}</span></div></div>'
            view += f'</div><p class="note">Read left to right for {l0}–{l1} of 34 {status} in the longer-telomere group. Read bottom to top for {s0}–{s1} of 63 in the shorter group.</p><div class="scenario"><label>Short group <input type="range" min="{s0}" max="{s1}" value="{s1}" step="1"><output>{s1}</output></label><label>Long group <input type="range" min="{l0}" max="{l1}" value="{l1}" step="1"><output>{l1}</output></label><div class="out"><span>Gain vs original mix</span><output></output></div><div class="out"><span>Gain vs new mix</span><output></output></div><small>Tap a tile or move the sliders. Positive scores mean less error with telomere length (Brier gain × 1,000).</small></div></article>'
            views.append(view)
            if h == "two":
                a, b = item["joint"]["age"]
                rows.insert(
                    0,
                    f"<tr><td>{label}</td><td>{fmt(item['points']['age'])}</td><td>{fmt(a)} to {fmt(b)}</td></tr>",
                )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@@CASES@@", "".join(views))
        .replace("@@ROWS@@", "".join(rows))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
