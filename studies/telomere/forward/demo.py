"""Render the study from aggregate reports only. No participant rows or scripts from sources."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def render():
    def report(name):
        return json.loads((HERE / (name + ".json")).read_text())

    first = report("results")["telomere"]
    repeat = report("retest")
    check = report("counts")
    different = report("match")["comparisons"]["main"]
    lo_diff, hi_diff = different["difference"][1:]
    aligned = report("identity")
    t = aligned["telomere"]

    def ruler(name, v):
        return f'<div class="ruler"><span>{name}</span><div class="bar"><span style="width:{v * 100:.3f}%"></span></div><strong>{100 * v:.1f}%</strong></div>'

    buttons = ""
    cases = ""
    for k, label in [
        ("cognition", "Cognition"),
        ("physiological", "Physiol. age"),
        ("functional", "Function"),
        ("frailty", "Frailty"),
    ]:
        x = aligned["matched"][k]
        if x["n"] != check[k]["n"] or x["correct"] != check[k]["same"]:
            raise ValueError("verification failed")
        n = x["n"]
        desc = f"Among {n} pairs, {x['correct']} kept the same order on this measure, {n - x['correct'] - x['ties']} reversed and {x['ties']} tied at least once."
        buttons += f'<button type="button">{label}</button>'
        cases += f"""<article class="case"><div>{ruler(label, x["accuracy"][0])}{ruler("Telomeres", x["same_people_telomere"])}</div>
        <b>{n} pairs</b><p>{desc} For telomeres, {check[k]["telomere_same"]} kept their order.</p></article>"""
    errors = "".join(
        f"<span>{name}</span><strong>{repeat['rmse'][k]:.4f}</strong>"
        for k, name in [
            ("own", "Own reading"),
            ("paired", "Both readings"),
            ("mean", "Family average"),
            ("swapped", "Both readings, swapped"),
        ]
    )
    g, lo, hi = first["gain"]["own"]
    same = t["correct"]
    n = t["n"]
    fields = {
        "STABLE": same,
        "COUNT": n,
        "FLIP": n - same,
        "TILES": "<i></i>" * same + '<i class="rev"></i>' * (n - same),
        "RANGE": f"{100 * t['accuracy'][1]:.1f}% to {100 * t['accuracy'][2]:.1f}%",
        "BUTTONS": buttons,
        "CASES": cases,
        "IMPROVE": f"{g:.1f}%",
        "UNCERTAIN": f"{lo:.1f}% to {hi:.1f}%".replace("-", "−"),
        "ERRORS": errors,
        "ACROSS": ruler("Across", different["unrelated"][0])
        + ruler("Within", different["twins"][0]),
        "MATCHES": different["comparisons"],
        "FAMILIES": different["families"],
        "GAP": f"{100 * lo_diff:.1f} to {100 * hi_diff:+.1f}".replace("-", "−"),
    }
    page = (HERE / "layout.html").read_text()
    for k, v in fields.items():
        page = page.replace("@@" + k + "@@", str(v))
    return page


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
