"""Render a self-contained comparison using the replayed aggregate scores."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fmt(x):
    return f"{x:+.1f}%".replace("-", "−")


def switch(heading, items):
    controls = "".join(f'<button type="button">{key}</button>' for key in items)
    body = "".join(f'<div class="layer">{value}</div>' for value in items.values())
    return f'<div class="switcher"><nav aria-label="{heading}">{controls}</nav><div class="stack" aria-live="polite" aria-atomic="true">{body}</div></div>'


def build():
    d = json.loads((ROOT / "joint.json").read_text())
    clinical = {}
    for key, label, info in [
        (
            "clinical",
            "Clinical history",
            "Age, starting cognitive status and motor stage. This was the original comparison.",
        ),
        (
            "age_cognition",
            "Age + cognition",
            "Dropping motor stage improved the comparison model. The range now crosses zero.",
        ),
        (
            "source_prevalence",
            "One fixed rate",
            "Giving everyone the training group’s average event rate beat the clinical comparison. The remaining advantage is uncertain.",
        ),
    ]:
        obj = d["transfer"][key]
        lo, hi = obj["interval"]
        gain = obj["gain"]
        if not -100 <= lo <= gain <= hi <= 100:
            raise ValueError("Chart scale")
        clinical[
            label
        ] = f"""<div class="keyrow"><b class="big">{fmt(gain)}</b><p><b>{label}.</b> {info}</p></div>
<div class="chart"><div class="spread label"><span>95% range</span><span>{fmt(lo)} to {fmt(hi)}</span></div>
<div class="track"><i class="ci" style="--x:{50 + lo / 2}%;--w:{(hi - lo) / 2}%"></i><i class="dot" style="--p:{50 + gain / 2}%"></i></div>
<div class="axis"><span>−100% · worse</span><span>No change</span><span>+100% · better</span></div></div>
<div class="note">Brier score, lower is better<div class="spread"><span>{label}</span><b>{obj["base"]:.4f}</b></div><div class="spread"><span>Full model with telomeres</span><b>{obj["linked"]:.4f}</b></div></div>"""
    assays = {}
    for key, name in [
        ("latest", "Latest only"),
        ("first", "First only"),
        ("both", "Separate weights"),
    ]:
        metric = "pooled_vs_" + key
        obj = d["all_panels"][metric]
        lo, hi = obj["interval"]
        html = f'<div class="label">{name} · five-study average {fmt(obj["gain"])}</div><div class="note">95% range {fmt(lo)} to {fmt(hi)}</div>'
        for panel, title in [
            ("swedish", "NYPUM"),
            ("maternal", "Panelli"),
            ("prague", "Prague"),
            ("bee", "BEE saliva"),
            ("satsa", "SATSA twins"),
        ]:
            gain = d[panel][metric]["gain"]
            if abs(gain) > 35:
                raise ValueError("Bar scale")
            tint = "green" if gain >= 0 else "rust"
            size = gain * 50 / 35
            html += f'<div class="row"><span>{title} · {d[panel]["complete"]}</span><div class="track"><i class="bar {tint}" style="--x:{min(50, 50 + size)}%;--w:{abs(size)}%"></i></div><strong class="{tint}">{fmt(gain)}</strong></div>'
        assays[name] = html
    return (
        (ROOT / "template.html")
        .read_text()
        .replace("@@CLINICAL@@", switch("Clinical comparison", clinical))
        .replace("@@ASSAY@@", switch("Assay comparison", assays))
    )


def check():
    if (ROOT / "demo.html").read_text() != build():
        raise ValueError("Demo changed")


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(build())
