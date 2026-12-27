"""Render the offline comparison from aggregates only."""

from .sources import HERE


def fmt(v, d=0):
    return f"{v:,.{d}f}".replace("-", "−")


def panel(metric, note, rows, foot, scale, unit=" bp"):
    bars = ""
    for name, low, high in rows:
        ispoint = high is None
        label = fmt(low, 2 if unit == "%" else 0) + unit
        if ispoint:
            low, high = sorted([0, low])
        else:
            label = fmt(low) + " to " + fmt(high)
        if not -scale <= low <= high <= scale:
            raise ValueError("Axis changed")
        bars += f'<div><div class="metric"><span>{name}</span><b>{label}</b></div><div class="rail"><i class="{"bad" if high <= 0 or low < 0 else ""}" style="width:{(high - low) * 50 / scale:.4f}%;left:{50 + low * 50 / scale:.4f}%"></i></div></div>'
    cls = "bad" if metric.startswith("−") else ""
    return f'<article class="{cls}"><div class="score"><strong>{metric}</strong><p>{note}</p></div><div class="plot chance">{bars}</div><p class="output">{foot}</p></article>'


def rankplot(label, items):
    bars = []
    for k, v in sorted(items.items(), key=lambda p: -p[1][0]):
        gain = v[0]
        bars.append(
            f'<i class="{"chosen" if k == "Signature_9" else ""}" style="height:{abs(gain) * 1.5:.4f}%;bottom:{24 + min(0, gain) * 1.5:.4f}%" title="{k} · {fmt(gain, 2)}%"></i>'
        )
    return f'<div class="metric"><span>{label}</span><b>SBS9 · {fmt(items["Signature_9"][0], 2)}%</b></div><div class="ranks" role="img" aria-label="SBS9 ranked first of 48 patterns in {label}">{"".join(bars)}</div>'


def render():
    import json

    def read(k):
        return json.loads((HERE / (k + ".json")).read_text())

    d = read("signature")
    a = read("audit")
    h = read("specificity")
    v = a["full_transfer"]
    panels = []
    for k, label, other in [("uk", "UK", "Spain"), ("spain", "Spain", "the UK")]:
        u = d[k]
        b = a["refit"][k]["fixed"]
        panels.append(
            panel(
                fmt(b[0], 1) + "%",
                f"lower mean squared error in {label} samples using the SBS9 weight from {other}. Across 500 refits the middle 95% ran from {fmt(b[1], 1)}% to {fmt(b[2], 1)}%.",
                [
                    ("Imported weight", b[0], None),
                    ("Locally fitted weight", u["main"]["local"][0], None),
                    ("Stronger nonlinear controls", u["quadratic"]["fixed"][0], None),
                    ("Comparison sample", u["normal"]["fixed"][0], None),
                ],
                "The other weights learn from separate "
                + label
                + " samples. We see no clear advantage over learning the SBS9 weight locally. Predicting the paired comparison sample shows no clear gain.",
                40,
                "%",
            )
        )
    panels.append(
        panel(
            fmt(v["spain_to_uk"]["raw"][0], 1) + "%",
            "error reduction when the entire Spanish model moved to the UK. Its average prediction was too low. The UK model traveled better.",
            [
                (label, v[k]["raw"][0], None)
                for k, label in [
                    ("spain_to_uk", "Spain → UK"),
                    ("uk_to_spain", "UK → Spain"),
                    ("spain_to_germany", "Spain → Germany"),
                    ("uk_to_germany", "UK → Germany"),
                ]
            ],
            "All coefficients stayed fixed. This separate test used three common predictors. German samples came from 100 people with a different disease, B-cell lymphoma.",
            40,
            "%",
        )
    )
    panels.append(
        panel(
            fmt(a["quantitative"]["fixed"][0], 1) + "%",
            "less error after giving both models a detailed IGHV measurement for 245 UK cases. That measurement can help distinguish subtypes of leukemia.",
            [
                ("UK · quantitative IGHV", a["quantitative"]["fixed"][0], None),
                ("UK · length estimate", d["uk"]["length"]["fixed"][0], None),
                ("UK · SBS9 above zero", a["positive"]["uk"]["fixed"][0], None),
                ("Spain · SBS9 above zero", a["positive"]["spain"]["fixed"][0], None),
            ],
            "Only 39 Spanish samples had detectable SBS9. Within those, the 95% range spanned −22.6% to +26.4%. A simple presence flag may explain much of the Spanish result.",
            40,
            "%",
        )
    )
    text = (HERE / "template.html").read_text().replace("@panels@", "".join(panels))
    for k, label in [("uk", "UK"), ("spain", "Spain"), ("germany", "Germany")]:
        if k != "uk":
            text = text.replace("@" + k + "plot@", rankplot(label, h[k]["all"]))
        if k != "germany":
            text = text.replace("@" + k + "curve@", json.dumps(a["refit"][k]["curve"]))
    return text


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
