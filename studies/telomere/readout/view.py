"""Generate standalone research notes from the archived aggregates."""

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def section(label, choices):
    buttons = "".join(
        f'<button type="button" aria-pressed="{str(j == 0).lower()}">{escape(item[0])}</button>'
        for j, item in enumerate(choices)
    )
    layers = []
    for _, title, main, value, body in choices:
        layers.append(
            f'<article class="layer"><div class="spread"><h3>{title}</h3>{value}</div>{main}<p class="note">{body}</p></article>'
        )
    return f'<nav class="buttonset" aria-label="{label}">{buttons}</nav><div class="stack" aria-live="polite">{"".join(layers)}</div>'


def badge(x):
    tone = "risk" if x < 0 else "good"
    return f'<strong class="kpi {tone}">{x:+.2f}%</strong>'.replace("-", "−")


def bars(rows, scale, places=5):
    return (
        '<div class="rates">'
        + "".join(
            f'<div class="rate"><span>{label}</span><span class="bar"><i class="fill" style="width:{100 * x / scale:.4f}%"></i></span><b>{x:.{places}f}</b></div>'
            for label, x in rows
        )
        + "</div>"
    )


def family(t):
    normal = t["other_matches"]
    paired = t["matched"]
    choices = []
    for tab, title, key, body in [
        (
            "Different families",
            "Replace the twin",
            normal,
            "We redrew the family assignments each time. In 15 of 500 runs, the substitutes matched or beat the real twins. Personal history alone still did better.",
        ),
        (
            "Paired families",
            "Fixed replacement",
            paired,
            "We paired similar families once. Across 500 runs we changed which twin supplied each substitute reading. None did as well as the real twins. Each family always had the same replacement.",
        ),
    ]:
        comp = key["no_partner_mse"]["own_free"]
        choices.append(
            (
                tab,
                title,
                bars(
                    [
                        ("Substitute, median", key["shifted_median"]),
                        ("With twin", key["actual"]),
                        ("Own history", comp),
                    ],
                    0.032,
                ),
                badge(100 * (1 - key["actual"] / comp)),
                body,
            )
        )
    return section("Replacement scheme", choices)


def audit(t):
    v = t["time_audit"]
    selected = [
        (
            "Original rule",
            "Equal weight across time",
            "blend",
            "Each visit contributes equally. This was the original rule. Its forecast had higher error than learning how much each of the person’s own readings mattered.",
        ),
        (
            "Learn timing",
            "Learn the weight of each visit",
            "mix",
            "In this later test we kept the same family mix at both visits, then learned separate weights for the visits. The uncertainty range includes a loss.",
        ),
        (
            "Recent only",
            "Use only the second visit",
            "recent_mix",
            "This follow-up also discards the person’s first reading. Using the latest reading alone was already better than using both personal readings on average.",
        ),
        (
            "All four",
            "Learn all four weights",
            "all",
            "This fit can choose different weights for each twin and visit. The extra freedom didn’t help on average. Each forecast still excludes the entire family.",
        ),
    ]
    layers = []
    for tab, title, k, why in selected:
        estimate, interval = v["relative_to_own"][k]
        if k == "blend":
            interval = t["comparisons"]["own"]["interval"]
        lo, hi = interval
        pos = lambda val: 100 * (val + 30) / 45
        chart = f"""<div class="plot"><p class="meta">95% range &nbsp; {lo:+.2f}% to {hi:+.2f}%</p>
        <div class="track"><i class="line" style="left:{pos(lo)}%;width:{pos(hi) - pos(lo)}%"></i><i class="dot" style="left:{pos(estimate)}%"></i></div>
        <div class="ticks"><span>−30%</span><span>−15%</span><span>0</span><span>+15%</span></div></div>"""
        layers.append((tab, title, chart, badge(estimate), why))
    return section("Forecast rule", layers)


def assay(d):
    c, p, m = d["cohorts"], d["paired"], d["calibration"]
    rows = c["mean_loss"]
    choices = [
        (
            "17 cohorts",
            "Model with lab method",
            bars(
                [("No method", rows["history"]), ("With method", rows["assay"])], 1.2, 4
            ),
            badge(c["reduction"]),
            "Adding the method helped in 11 of 17 cohorts. The model already knew age, elapsed time, sample size, blinding and how much initial readings varied. The 95% range runs from a 2.88% loss to a 10.63% gain.",
        )
    ]
    for j, method in enumerate(p["order"]):
        loss = p["loss"]
        rows = [
            ("One common rule", loss["pooled"][j]),
            ("Method rule", loss["same"][j]),
            ("Repeat baseline", loss["copy"][j]),
            ("Paired adjustment", m["loss"]["floor"][j]),
        ]
        message = (
            "Using the qPCR rule pulled individual predictions too close to the group average. After seeing this, we tried using agreement between assays at baseline to limit that correction."
            if not j
            else "The TRF rule was close to repeating the first reading. Both beat the common rule. A separate regression trained on other participants’ later readings was more accurate."
        )
        choices.append(
            (
                "20 men · " + method,
                method + " on the paired sample",
                bars(rows, 0.65, 4),
                badge(p["vs_pool"][j]),
                message,
            )
        )
    return section("Assay comparison", choices)


def html():
    d = json.loads((HERE / "results.json").read_text())
    t = d["twins"]
    c = t["time_audit"]["envelopes"]["blend"]
    final = (HERE / "template.html").read_text()
    for marker, part in {
        "FAMILY": family(t),
        "AUDIT": audit(t),
        "ASSAY": assay(d),
        "CURVE": json.dumps(c["quadratic"]),
        "BEST": f"{100 * c['weight']:.1f}",
        "MAX": f"{c['max_gain']:.3f}",
    }.items():
        final = final.replace("@@" + marker + "@@", part)
    return final


def check():
    if (HERE / "demo.html").read_text() != html():
        raise ValueError("Offline demo changed")
