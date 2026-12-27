"""Static research exhibit. No calls to external services."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def deck(name, items):
    controls = "".join(
        f'<button type="button" aria-controls="{name}{i}">{key}</button>'
        for i, (key, _) in enumerate(items)
    )
    panels = "".join(
        f'<article class="case" id="{name}{i}">{panel}</article>'
        for i, (_, panel) in enumerate(items)
    )
    return f'<div class="tools">{controls}</div><div class="stack" aria-live="polite">{panels}</div>'


def render():
    result = json.loads((HERE / "results.json").read_text())
    models = result["models"]
    shared = result["shared"]["main"]
    items = []
    for key, n, title, copy in [
        (
            "Independent",
            models["independent"]["total"],
            "If the four readings were independent",
            "In 19,999 random rearrangements preserving each rate, the highest count was 10.",
        ),
        (
            "Healthy",
            models["fresh"]["total"],
            "Using correlations from healthy blood",
            "The model learns which readings tend to move together from 131 complete fresh samples.",
        ),
        (
            "Adjusted",
            sum(map(sum, shared["fresh"]["hits"])),
            "Allowing extra variation shared by all cells",
            "This exploratory fit gives everyone a common shift across cell types, in addition to the healthy correlations.",
        ),
        (
            "Common only",
            sum(map(sum, shared["common"]["hits"])),
            "Giving every pair the same correlation",
            "This simpler comparison ignores which cells are biologically closer. It comes closest to the total.",
        ),
    ]:
        items.append(
            (
                key,
                f'<div class="row"><b>{n:.2f}</b><h3>{title}</h3></div><div aria-hidden="true" class="chart" style="--pct:{100 * n / 30}%;--size:{3000 / n}%"><i></i><span>25 observed</span></div><small>{copy}</small>',
            )
        )
    labels = []
    for j in [0, 1, 2, 3, 6]:
        info = result["tipping"][j]
        name = "Published" if j == 0 else f"+{j} case" + ("s" if j > 1 else "")
        low = "Four subsets" if info["bulk"] > info["detail"] else "Bulk"
        labels.append(
            (
                name,
                f'<div class="metrics"><div><span class="cap">Bulk</span><strong>{info["bulk"]:.5f}</strong></div><div><span class="cap">Four subsets</span><strong>{info["detail"]:.5f}</strong></div></div><p>{name} · {low} had lower error.</p>',
            )
        )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@@MODELS@@", deck("model", items))
        .replace("@@LABELS@@", deck("label", labels))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
