"""Build the offline study with illustrative values, never donor data."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def render():
    raw = (HERE / "layout.html").read_text()
    a = json.loads((HERE / "anchor.json").read_text())
    result = json.loads((HERE / "results.json").read_text())["subsets"]
    labels = ["Naïve T", "Memory T", "B cells", "NK"]
    ids = [0, 1, 3]
    example = [-0.2, -0.8, 0.1]
    rules = [[b[2][j] for j in ids] for b in a["rules"]]
    inputs = "".join(
        f'<label>{labels[j]}<input type="range" value="{v}" step=".05" min="-2" max="2" aria-label="{labels[j]} difference in kb"><output>{v:.2f} kb</output></label>'
        for j, v in zip(ids, example, strict=True)
    )
    buttons = "".join(
        f'<button type="button">{label}</button>'
        for label in ["T + NK", "T + B", "Fifth group"]
    )
    cases = ""
    for i, linked in enumerate(((0, 3), (1, 2), ())):
        nodes = "".join(
            f'<span class="{"linked" if j in linked else ""}">{label}</span>'
            for j, label in enumerate(labels)
        )
        if i < 2:
            val = sum(w * v for w, v in zip(rules[i], example, strict=True))
            title = "Predicted B cell difference"
            line = f"{val:.3f} kb"
            note = f"{labels[linked[0]]} and {labels[linked[1]]} share an extra fluctuation. The model gives memory T cells {rules[i][1] * 100:.1f}% of the weight when estimating B cells."
        else:
            title = "Granulocyte check in healthy blood"
            line = "Inconclusive"
            note = "An extra reading could separate these explanations. After age and sex adjustment, the naïve T and NK signal persisted in frozen samples but was uncertain in fresh samples."
            nodes = '<span>Naïve T</span><span>Memory T</span><span>B + NK</span><span class="linked">Granulo.</span>'
        cases += f'<article class="case"><h3>{title}</h3><b>{line}</b><div class="nodes">{nodes}</div><p>{note}</p></article>'
    bars = ""
    for k, name in [
        ("mean", "Simple average"),
        ("ridge", "Transplant ridge"),
        ("profile", "Healthy profile"),
        ("ols", "Healthy regression"),
    ]:
        value = result["rmse"][k]
        bars += f'<div class="sample"><span>{name}</span><div class="bar"><span style="width:{100 * value:.2f}%"></span></div><strong>{value:.3f}</strong></div>'
    g, lo, hi = result["gain"]["mean"]
    for k, v in {
        "INPUTS": inputs,
        "BUTTONS": buttons,
        "CASES": cases,
        "BARS": bars,
        "RULES": json.dumps(rules),
        "DUAL": f"{a['rmse'][0]:.3f}",
        "GAIN": f"{g:.1f}",
        "LO": f"{lo:.1f}",
        "HI": f"{hi:.1f}",
    }.items():
        raw = raw.replace("@@" + k + "@@", v)
    return raw


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
