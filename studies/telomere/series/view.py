"""Render offline cards with measured and scrambled forecasting comparisons."""

import json

from .sources import HERE


def pct(v):
    return f"{v:+.1f}%".replace("-", "−")


def panel(title, description, bars, footer):
    parts = []
    for label, v in bars:
        span = abs(v) * 1.8
        if span > 50:
            raise ValueError("Measurement exceeds chart range")
        left = 50 - span if v < 0 else 50
        parts.append(
            f'<div class="chance"><div class="metric"><span>{label}</span><b>{pct(v)}</b></div><div class="rail" aria-hidden="true"><i class="{"bad" if v < 0 else ""}" style="left:{left}%;width:{span}%"></i></div></div>'
        )
    return f'<article><div class="score"><strong>{title}</strong><p>{description}</p></div><div class="plot">{"".join(parts)}</div><p class="output">{footer}</p></article>'


def render():
    o = json.loads((HERE / "order.json").read_text())
    t = json.loads((HERE / "target.json").read_text())
    cards = []
    for name, desc in [
        (
            "sweden",
            "Sweden, nine measures including blood telomeres, four DNA methylation clocks and four measures of health and function.",
        ),
        (
            "california",
            "California, 321 participants with four visits. We used grip strength, lean mass and fat mass.",
        ),
    ]:
        separate, shared = o[name]["average"]
        cards.append(
            panel(
                pct(shared["shuffle"][0]),
                "average gain after scrambling. " + desc,
                [
                    ("Shared reading · observed", shared["real"]),
                    ("Shared reading · shuffled", shared["shuffle"][0]),
                    ("Separate readings · observed", separate["real"]),
                    ("Separate readings · shuffled", separate["shuffle"][0]),
                ],
                f"The rule beat the timing and demographic model on average in {shared['positive']} of 199 shuffles with a shared reading, and {separate['positive']} of 199 without.",
            )
        )
    r = t["metrics"]["telomere"]["gain"]
    cards.append(
        panel(
            pct(r["middle_base"][0]),
            "against demographics and timing for blood telomere change in 163 people in Sweden. The result depends on what the comparison knows.",
            [
                ("Shared · versus timing", r["middle_base"][0]),
                ("Separate · versus timing", r["first_base"][0]),
                ("Shared · versus last reading model", r["middle_latest"][0]),
                ("Shared · versus full history", r["middle_history"][0]),
            ],
            "Using the shared reading lost to a model fitted on the three earlier readings on average. The uncertainty range includes both wins and losses.",
        )
    )
    cards.append(
        panel(
            "3 → 4",
            "is always the target. The rule predicts a partial reversal of the earlier change. Here it competes with models allowed to learn from all three earlier readings.",
            [
                (label, values[k + "_history"][0])
                for label, values, k in [
                    ("Sweden · visits 2 → 3", t["gain"], "middle"),
                    ("Sweden · visits 1 → 3", t["gain"], "long"),
                    (
                        "California · visits 2 → 3",
                        o["california"]["average_gains"],
                        "middle",
                    ),
                    (
                        "California · visits 1 → 3",
                        o["california"]["average_gains"],
                        "long",
                    ),
                ]
            ],
            "Both versions use visit three. Neither beat the full history model on average in either cohort. All four resampling ranges include zero.",
        )
    )
    return (HERE / "template.html").read_text().replace("@panels@", "".join(cards))


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
