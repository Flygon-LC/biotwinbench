"""Render an offline comparison of five selected regions and the full-panel test."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ["UK sequence", "UK qPCR", "US · EUR", "US · AFR", "US · AMR"]


def swap(items):
    return "".join(
        f'<span class="{"shown" if not i else ""}" aria-hidden="{str(bool(i)).lower()}">{s}</span>'
        for i, s in enumerate(items)
    )


def render():
    result = json.loads((ROOT / "results.json").read_text())["primary"]
    extra = json.loads((ROOT / "discordance.json").read_text())
    data = json.loads((ROOT / "summary.json").read_text())
    choices = ["DOC2B", "HBB", "TERC", "TERT", "STN1"]
    text = (ROOT / "layout.html").read_text()
    buttons = []
    ids = []
    states = []
    vals = [[] for _ in LABELS]
    for i, gene in enumerate(choices):
        buttons.append(f'<button aria-pressed="{str(not i).lower()}">{gene}</button>')
        studies = [extra["groups"][k]["exact"][gene] for k in ("EUR", "AFR", "AMR")]
        ref = studies[0]
        ids.append(f"{gene} · {ref['id']} · {ref['a1']} allele")
        (r,) = [
            v for v in data["uk"] if v[3] == ref["id"] and v[0] in ("TelSeq", "qPCR")
        ]
        a, b = r[4:6]
        (q,) = [
            data["uk_pcr"][name]
            for name in (f"{r[1]}:{r[2]}:{a}:{b}", f"{r[1]}:{r[2]}:{b}:{a}")
            if name in data["uk_pcr"]
        ]
        points = [(ref["sequence"], r[11]), (ref["pcr"], q[2])] + [
            (v["us"], v["se"]) if v else (None, None) for v in studies
        ]
        poses = []
        for j, (beta, se) in enumerate(points):
            if beta is None:
                poses.append(["translateX(0%)", "scaleX(0)", 0])
                vals[j].append("—")
                continue
            if abs(beta) + 1.96 * se > 0.2:
                raise ValueError("Adjust axis")
            poses.append(
                [f"translateX({250 * beta:.5f}%)", f"scaleX({9.8 * se:.6f})", 1]
            )
            vals[j].append(
                f"{beta:+.3f}".replace("-", "−") if abs(beta) >= 0.0005 else "0.000"
            )
        states.append(poses)
    lines = []
    for j, label in enumerate(LABELS):
        x, w, v = states[0][j]
        lines.append(
            f'<div class="line {"uk" if j < 2 else "us"}"><span>{label}</span><div class="track" aria-hidden="true"><div class="mark" style="transform:{x};opacity:{v}"><div class="range" style="transform:{w}"></div></div></div><div class="num swap">{swap(vals[j])}</div></div>'
        )
    names = {
        "position": "Our distance rule",
        "sequence": "Sequencing",
        "pcr": "qPCR",
        "average": "Assay average",
        "joint": "Both assays, fitted weights",
        "interaction": "Separate weights by distance",
        "ridge": "Flexible ridge regression",
    }
    table = "".join(
        f"<tr><td>{n}</td><td>{result['scores'][k]['loss']:.2f}</td></tr>"
        for k, n in names.items()
    )
    verdict = (
        "Both did, though only narrowly in AMR."
        if extra["pooled"]["DOC2B"]["both"]
        else "The two estimates did not both pass."
    )
    control = (
        "The two estimates had opposite signs. TERT kept its direction in both groups. "
        "The US AMR file lacked exact matches for TERC and STN1, so the full replication check is incomplete."
    )
    general = "A second rule flagged extreme disagreements between assays. It cut error against a simpler combined measure by 6.1% in AFR and 2.6% in AMR. Both uncertainty ranges include zero. Removing the two flagged regions erased the gains."
    if extra["general_gain"]:
        raise ValueError("Revisit assessment")
    for key, s in {
        "table": table,
        "states": json.dumps(states),
        "lines": "".join(lines),
        "buttons": "".join(buttons),
        "ids": swap(ids),
        "verdict": verdict,
        "controls": control,
        "general": general,
    }.items():
        text = text.replace("%%" + key + "%%", s)
    return text


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(render())
