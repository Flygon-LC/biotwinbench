"""Render a fully local, progressively enhanced explorer from aggregate scores."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def switch(label, options):
    buttons = "".join(f'<button type="button">{name}</button>' for name in options)
    panels = "".join(f'<div class="layer">{body}</div>' for body in options.values())
    return f'<div class="switcher"><nav aria-label="{label}">{buttons}</nav><div class="stack" aria-live="polite">{panels}</div></div>'


def bounds(lo, hi, scale=50):
    if not -scale <= lo <= hi <= scale:
        raise ValueError("Range outside plot")

    def bar(a, b, style):
        return f'<i class="{style}" style="--left:{50 * (1 + a / scale):.4f}%;--width:{50 * (b - a) / scale:.4f}%"></i>'

    parts = [bar(min(0, lo), min(0, hi), "neg"), bar(max(0, lo), max(0, hi), "pos")]
    return f'<div class="band" aria-hidden="true">{"".join(parts)}</div><div class="legend"><span>{scale}% worse</span><span>No gain</span><span>{scale}% better</span></div>'


def interval(pair):
    return " to ".join(f"{v:+.1f}%".replace("-", "−") for v in pair)


def row(label, value, style):
    return f'<div class="row {style}"><span>{label}</span><div class="rail" aria-hidden="true"><div class="fill" style="--width:{100 * value / 1.1:.4f}%"></div></div><b>{value:.3f}</b></div>'


def family(data):
    f = data["families"]
    history = data["post_score"]["family_history"]
    panels = {}
    for i, label in enumerate(["First visit only", "Include follow-up"]):
        options = [
            ("Repeat last", f["rmse"]["repeat"], ""),
            ("Mean change", f["rmse"]["drift"], ""),
            ("One cell type", f["rmse"]["own"], ""),
            ("Both types", f["rmse"]["paired"], "" if i else "good"),
        ]
        if i:
            options.append(("Add later change", history["rmse"]["learned"], "good"))
            gain = history["gain_pct"]["learned_vs_both"]
            note = "The model now sees how much granulocytes changed. This is an estimate made at the second visit."
            ci = history["inference_pct"]["learned_vs_both"]
            low, high = ci["low"][0], ci["high"][0]
            summary = "lower error than using both starting readings."
        else:
            gain = f["gain_pct"]["paired_vs_own"]
            summary = "lower error than using just the starting lymphocyte reading."
            note = "Use starting lymphocyte and granulocyte lengths to forecast later lymphocyte length."
            low, high = data["post_score"]["families"]["exact_interval_pct"][
                "paired_vs_own"
            ]
        panels[label] = f"""<div><h3>{label}</h3><div class="num">{gain:.1f}%</div>
            <p class="summary">{summary}</p><p class="note">{note}</p></div>
            <div><div class="eyebrow">Prediction error · kb</div>{"".join(row(*v) for v in options)}
            <p class="note">95% family resampling range for the gain<br><strong>{interval([low, high])}</strong></p></div>"""
    return switch("When are measurements available?", panels)


def pairings(data):
    panels = {}
    for t, v in data["surgery"]["tolerance"].items():
        d = v["copy_vs_zero"]
        panels[
            t
        ] = f"""<div class="eyebrow">BMI gap up to {t} · {v["count"]:,} pairings</div>
        <div class="kpi">{interval(d)}</div><p>Reduction in root mean squared error compared with predicting no change.</p>{bounds(*d)}"""
    return switch("Maximum BMI difference", panels)


def noise(data):
    cut = data["post_score"]["weight_loss"]["scenarios"]["0.05_0.01"][
        "required_equal_noise_per_visit_kb"
    ]
    a, b = cut
    options = {}
    for sd in [0.2, 0.4, None]:
        if sd is None:
            label = "Explain it all"
            value = f"{a:.2f} to {b:.2f} kb"
            text = "Shared error of this size per visit could explain all the observed covariance if the true changes were unrelated. The required size varies by pairing."
        else:
            label = f"{sd:.2f} kb"
            value = f"{100 * (sd / b) ** 2:.1f}% to {100 * (sd / a) ** 2:.1f}%"
            text = f"of the link remaining after accounting for starting BMI and weight-loss group could come from shared error of {sd:.2f} kb per visit."
        options[label] = (
            f'<div class="eyebrow">Shared error · {label}</div><div class="kpi">{value}</div><p>{text}</p>'
        )
    return switch("Shared error standard deviation at each visit", options)


def stress(data):
    s = data["stress"]["two_pixels"]
    f = s["post_score_subset"]
    last = f["figure6_check"]
    options = {}
    for label, k, note in [
        (
            "2 charts",
            s["forecast"],
            "At two pixels of tolerance, some pairings help and others hurt.",
        ),
        (
            "3 charts",
            f["forecast"],
            "Requiring the subset of 17 people in the third chart to fit narrows the range. It still includes both gains and losses.",
        ),
    ]:
        g = k["cd14_minus"]["both"]["reduction_pct"]["own"]
        count = k.get("assignments", f["forecast_assignments"])
        options[label] = (
            f'<div class="eyebrow">{label} · {count:,} possible paths</div><div class="kpi">{interval(g)}</div><p>{note}</p>{bounds(*g, 30)}'
        )
    g = last["forecast"]["cd14_minus"]["reduction_pct"]["own"][0]
    options["4 charts"] = f"""<div class="eyebrow">4 charts · One path</div>
        <div class="kpi bad">{abs(g):.1f}% worse</div><p>One alignment fits at two pixels, and none at one pixel. We cannot verify the true pairs from these plots.</p>
        <div class="band" aria-hidden="true"><i class="neg" style="--left:{50 * (1 + g / 30) - 0.5}%;--width:1%"></i></div>
        <div class="legend"><span>30% worse</span><span>No gain</span><span>30% better</span></div>"""
    return switch("Require consistency with more charts", options)


def caps(data):
    values = data["post_score"]["affine"]["baltimore"]
    panels = {}
    for k, label, wording in [
        ("t_b", "B → T", "T-cell change from B-cell change"),
        ("t_monocyte", "Monocytes → T", "T-cell change from monocyte change"),
        ("pbmc_b", "B → Mix", "Mixed blood cell change from B-cell change"),
        ("pbmc_t", "T → Mix", "Mixed blood cell change from T-cell change"),
    ]:
        row = values[k]
        value = row["nominal"]
        text = (
            "The target remains possible. T cells are part of the mixture."
            if row["possible_at_five"]
            else "Even allowing for rounding, this pair cannot clear 5% with a simple line."
        )
        panels[label] = f"""<h3>{wording}</h3>
        <div class="kpi">{value:.2f}% ceiling</div><p>Reported R² of {row["r_squared"]:.4f}. {text}</p>
        <div class="meter" aria-hidden="true"><i style="--width:{10 * value:.4f}%"></i></div>
        <div class="spread note"><span>0%</span><span>10%</span></div>"""
    return switch("Select predictor and target", panels)


def build():
    data = json.loads((HERE / "results.json").read_text())
    html = (HERE / "template.html").read_text()
    for tag, fn in [
        ("FAMILY", family),
        ("PAIR", pairings),
        ("NOISE", noise),
        ("STRESS", stress),
        ("CAP", caps),
    ]:
        html = html.replace("@@" + tag + "@@", fn(data))
    if "@@" in html:
        raise ValueError("Panel missing")
    return html


def check():
    if build() != (HERE / "demo.html").read_text():
        raise ValueError("Explorer out of date")


if __name__ == "__main__":
    (HERE / "demo.html").write_text(build())
    check()
