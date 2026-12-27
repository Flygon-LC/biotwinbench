"""Generate a standalone pair-level display from published rank summaries."""

import json

from .evaluate import HERE


def read(name):
    return json.loads((HERE / f"{name}.json").read_text())


def matrix():
    d = read("reverse")["forward"]
    a, b, c = d["parameters"]["both"]
    t = read("lipo")["per_rank_codes"]
    h = read("limits")["dd"]
    order = sorted(range(len(t)), key=lambda j: (h[j], j))
    pred = [a + b * (i + 0.5) / len(t) + c * (int(k) // 2) for i, k in enumerate(t)]
    pairs = []
    for i in order:
        if int(t[i]) % 2:
            for j in order:
                if not int(t[j]) % 2:
                    pairs.append((i > j, pred[i] > pred[j], h[i] == h[j]))
    if any(x and not y for x, y, _ in pairs):
        raise ValueError("Need an extra legend entry")
    dots = "".join(
        '<i class="'
        + ("ok" if x else "add" if y else "err")
        + (" same" if s else " cross")
        + '"></i>'
        for x, y, s in pairs
    )
    values = []
    for selected in (pairs, [p for p in pairs if p[2]]):
        content = sum(p[0] for p in selected)
        joint = sum(p[1] for p in selected)
        values.append(
            [
                f"{content} / {len(selected)}",
                f"{joint} / {len(selected)}",
                f"+{joint - content}",
            ]
        )
    return dots, values


def sensitivity():
    types = read("stress")["corners"]["types"]
    rows = []
    deltas = []
    total = sum(d["n"] for d in types.values())
    for name, label in [("activity", "Activity alone"), ("both", "Both measurements")]:
        left, right = [types[h]["models"][name]["brier"] for h in ("DD", "PLEO")]
        deltas.append((left, right))
        error = (left * types["DD"]["n"] + right * types["PLEO"]["n"]) / total
        cls = " best" if name == "both" else ""
        rows.append(
            f'<div class="row" data-left="{left}" data-right="{right}"><span>{label}</span><div class="track"><div class="bar{cls}" style="transform:scaleX({error / 0.25})"></div></div><b class="count">{error:.4f}</b></div>'
        )
    a, b = deltas[0][0] - deltas[1][0], deltas[0][1] - deltas[1][1]
    return "".join(rows), a / (a - b)


def render():
    mix, point = sensitivity()
    report = read("results")["fixed"]
    short = read("stress")["shortcut"]
    rev = read("reverse")
    a, b = matrix()
    nums = ""
    for i, header in enumerate(["DNA alone", "With activity", "Extra correct"]):
        nums += f'<div class="cell"><small>{header}</small><div class="num swap"><span aria-hidden="false">{b[0][i]}</span><span aria-hidden="true">{b[1][i]}</span></div></div>'
    rows = ""
    for k, label in [
        ("activity", "Activity alone"),
        ("content", "DNA content alone"),
        ("both", "Both measurements"),
    ]:
        error = report["models"][k]["brier"]
        cls = " best" if k == "both" else ""
        rows += f'<div class="row"><span>{label}</span><div class="track"><div class="bar{cls}" style="width:{error / 0.04:.5%}"></div></div><b>{error:.5f}</b></div>'
    cards = ""
    for k, n, direction, body in [
        (
            "forward",
            "26 tumors",
            "Cell lines → tumors",
            "The estimate missed the observed rate by over ten points. The advantage over activity alone was uncertain.",
        ),
        (
            "reverse",
            "943 lines",
            "Tumors → cell lines",
            "The model overestimated positives fourfold. Activity alone gave lower probability error.",
        ),
    ]:
        d = rev[k]
        cards += f"""<div class="card"><span class="mono">{n} · AUC {d["models"]["both"]["auc"]:.3f}</span>
        <h3>{direction}</h3><p>Predicted <b>{d["models"]["both"]["predicted"]:.1%}</b> positive<br>Observed <b>{d["target_oracle"]["predicted"]:.1%}</b> positive</p><p>{body}</p></div>"""
    doc = (HERE / "template.html").read_text()
    for tag, v in {
        "MATRIX": a,
        "MIX": mix,
        "POINT": f"{point:.1%}",
        "NUMBERS": nums,
        "CARDS": cards,
        "ROWS": rows,
        "DNA": f"{report['gain']['content']:.1f}%",
        "ACT": f"{report['gain']['activity']:.1f}%",
        "SHORT": f"{short['models']['flag_and_content']['brier']:.5f}",
    }.items():
        doc = doc.replace(f"@@{tag}@@", v)
    if "@@" in doc:
        raise ValueError("Missing result")
    return doc


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
