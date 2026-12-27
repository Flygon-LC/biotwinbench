"""Generate a portable comparison of the two baselines and grouping choices."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row(name, metric):
    def fmt(x):
        return f"{x:+.2f}".replace("-", "−")

    def pos(x):
        if not -60 < x < 20:
            raise ValueError("Expand plot limits")
        return (60 + x) * 1.25

    x = metric["gain"]
    lo, hi = metric["interval"]
    kind = "loss" if x < 0 else "gain"
    return f'<div class="row {kind}"><span>{name}</span><div class="rail" aria-hidden="true" style="--lo:{pos(lo):.3f}%;--hi:{pos(hi):.3f}%;--x:{pos(x):.3f}%"><i></i><b></b></div><strong>{fmt(x)}%</strong><small>{fmt(lo)} to {fmt(hi)}</small></div>'


def build():
    a, b = [
        json.loads((HERE / (file + ".json")).read_text())
        for file in ("results", "mixture")
    ]
    panels = ""
    for mixed, css in [(True, "first"), (False, "second")]:
        parts = ""
        for s, title, label in [
            ("CML", "Leukemia study", "BCR::ABL1 status"),
            ("lymphocytes", "Lymphocyte study", "cell type"),
        ]:
            r = a[s]
            if mixed:
                t = b["all_states"][s]
                n = t["colonies"]
                by_total, by_zero = t["linked"]["total"], t["linked"]["zero"]
            else:
                n = r["test"]["colonies"]
                by_total, by_zero = r["linked_vs_total"], r["linked_vs_zero"]
            rule = "Allow differences in" if mixed else "Match on"
            parts += f"""<section><h2>{title}</h2><p>{r["test"]["people"]} donors · {n} colonies · {rule} {label}</p>
<div class="axis"><i>−60%</i><span>0</span><em>+20%</em></div>
{row("vs. total substitutions", by_total)}{row("vs. equal lengths", by_zero)}</section>"""
        note = (
            "Allow different cell groups within each donor and sampling context. This sensitivity check includes smaller cell groups."
            if mixed
            else "Primary test. Only compare colonies in the same cell group. Refit each model with this rule applied to its training data too."
        )
        panels += f'<div class="view {css}">{parts}<p class="guide">{note}</p></div>'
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
        .replace("@panels@", panels)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    out = HERE / "demo.html"
    if p.parse_args().check:
        if out.read_text() != build():
            raise SystemExit("Colony demo mismatch")
    else:
        out.write_text(build())
