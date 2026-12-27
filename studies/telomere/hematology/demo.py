"""Build the stand-alone missing blood reading comparison."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def signed(v):
    return f"{v:+.1f}".replace("-", "−")


def card(name, bridge, audit):
    out = bridge[name]
    rows = []
    for k, title in [
        ("uncalibrated", "Before calibration"),
        ("MNBG", "Calibrated without the paired reading"),
        ("full", "Calibrated with all three inputs"),
        ("pooled", "Regression with all three inputs"),
    ]:
        v = out["rmse"][k]
        rows.append(
            f'<div class="row"><div class="line"><span>{title}</span><span class="number">{v:.3f}</span></div><span class="track"><i style="width:{100 * v:.3f}%"></i></span></div>'
        )
    stats = []
    for k, title in [
        ("uncalibrated", "from calibration"),
        ("MNBG", "from the paired reading"),
        ("pooled", "versus regression"),
    ]:
        d = out["comparisons"][k]
        a, b = d["refit"]
        stats.append(
            f'<div><span class="value">{signed(d["gain"])}%</span><p>{title}</p><span class="legend">{signed(a)}% to {signed(b)}%</span></div>'
        )
    cells = audit[name]["byChannel"]
    pairs = []
    for i, label in enumerate(
        ["Naïve-enriched T", "Memory-enriched T", "Granulocytes", "B cells"]
    ):
        old, new = cells["uncalibrated"][i], cells["full"][i]
        pairs.append(
            f'<div class="pair"><div class="between"><span>{label}</span><strong>{old:.3f} → {new:.3f}</strong></div><div class="before" style="width:{old / 1.2 * 100:.3f}%"></div><div class="after" style="width:{new / 1.2 * 100:.3f}%"></div></div>'
        )
    other = "fresh" if name == "frozen" else "frozen"
    return f"""<article class="card {name}" aria-label="{name.capitalize()} samples">
    <p class="caption">Trained on {out["training"]} {other} samples. Calibrated on {out["calibration"]} {name} samples. Tested on {out["n"]} others.</p>
    <div class="board"><div class="tag">RMSE · kilobases · lower is better</div>
    <div class="rows">{"".join(rows)}</div>
    <div class="stats">{"".join(stats)}</div></div>
    <section><h2>Where did the error fall?</h2>
    <p>Granulocytes accounted for <strong>{100 * audit[name]["share"][2]:.0f}%</strong> of the drop in squared error. We adjusted the average for all four measurements and the spread for granulocytes.</p>
    <div class="key"><span>Before</span><span>After calibration</span></div>
    <div class="breakdown">{"".join(pairs)}</div><small>RMSE by cell group · kilobases</small>
    </section></article>"""


def render():
    b, a = [json.loads((HERE / f).read_text()) for f in ("bridge.json", "audit.json")]
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("%%cards%%", "".join(card(k, b, a) for k in ("frozen", "fresh")))
    )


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
