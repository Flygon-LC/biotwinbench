"""Build a standalone interactive comparison from public aggregate results."""

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = {
    "BRCA-US": "Breast · US",
    "OV-AU": "Ovary · Australia",
    "OV-US": "Ovary · US",
    "RECA-EU": "Kidney · Europe",
    "KIRC-US": "Kidney · US",
    "LIHC-US": "Liver · US",
    "LIRI-JP": "Liver · Japan",
    "PBCA-DE": "Medulloblastoma · Germany",
    "PACA-AU": "Pancreas · Australia",
    "PACA-CA": "Pancreas · Canada",
    "ESAD-UK": "Esophagus · UK",
    "HNSC-US": "Head and neck · US",
    "LUAD-US": "Lung adenocarcinoma · US",
    "LUSC-US": "Lung squamous · US",
}


def pct(x):
    return f"{x:+.2f}%".replace("-", "−")


def render():
    d, a = [
        json.loads((ROOT / (k + ".json")).read_text()) for k in ("match", "transfer")
    ]
    lst = [(f"Split {i + 1:02} · Spain", r) for i, r in enumerate(d["draws"])]
    other = [(NAMES[k.split("/")[0]], r) for k, r in sorted(d["other"].items())]

    def tile(label, row):
        l = escape(label)
        parts = []
        for key in ["main", "chance"]:
            sign = "+" if row[key] > 0 else "−"
            parts.append(
                f'<span class="{key} {"good" if row[key] > 0 else "bad"}">{sign}</span>'
            )
        return f'<button class="tile" disabled aria-pressed="false" aria-label="{l}, {pct(row["main"])} versus separate terms, {pct(row["chance"])} versus even odds" data-name="{l}" data-main="{pct(row["main"])}" data-chance="{pct(row["chance"])}">{"".join(parts)}</button>'

    def group(label, rows, css):
        wins = [sum(r[k] > 0 for _, r in rows) for k in ["main", "chance"]]
        if wins[0] != wins[1]:
            raise ValueError("Changed captions")
        return f'<div class="row"><strong>{label}</strong><b>{wins[0]} / {len(rows)}</b></div><div class="tiles {css}">{"".join(tile(*r) for r in rows)}</div>'

    g = group("Same people, new splits", lst, "splits") + group(
        "Other cancer groups", other, "cohorts"
    )

    def tr(label, row):
        return f'<tr><th scope="row">{escape(label)}</th><td>{pct(row["main"])}</td><td>{pct(row["chance"])}</td></tr>'

    table = tr("Leukemia · Spain", d["spain"]) + "".join(tr(*r) for r in other)
    for name, r in d["other"].items():
        if any(
            abs(a["groups"][name]["gains"][k] - r[k]) > 1.0e-6
            for k in ["main", "chance"]
        ):
            raise ValueError("Inconsistent group scores")
    if sum(v["n"] for v in a["groups"].values()) != 1065:
        raise ValueError("Coverage")
    return (
        (ROOT / "layout.html")
        .read_text()
        .replace("%%groups%%", g)
        .replace("%%table%%", table)
        .replace("%%mean%%", f"{-a['gains']['main']:.2f}%")
    )


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(render())
