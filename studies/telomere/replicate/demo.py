"""Generate a script-free comparison from aggregate measurements."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def pct(x):
    return f"{x:+.2f}%".replace("-", "−")


def ci(pair):
    return f"{pct(pair[0])} to {pct(pair[1])}"


def rail(val, kind, context):
    x = val["gain"]
    low, high = val["refit"]
    if not (-25 <= low <= x <= high <= 25):
        raise ValueError("chart range")
    return f"""<div class="rail"><strong>{kind} <span>{context}</span></strong><b class="big">{pct(x)}</b></div>
<div class="track {"good" if x > 0 else "bad"}" aria-hidden="true"><i class="segment" style="left:{50 + 2 * low:.3f}%;width:{2 * (high - low):.3f}%"></i><i class="dot" style="left:{50 + 2 * x:.3f}%"></i></div>
<div class="ci">95% interval {ci([low, high])}</div>"""


def render():
    def read(file):
        return json.loads((HERE / file).read_text())

    q = read("results.json")
    d = read("disagreement.json")
    final = read("last.json")
    t = read("tissue.json")
    inputs = labels = panels = css = cards = swap = ""
    for k, name in [("G", "Whole genome"), ("L", "Low-pass genome")]:
        h = q[k]
        inputs += f'<input id="{k}" type="radio" name="cohort" {"checked" if k == "G" else ""}>'
        labels += f'<label for="{k}">{name}</label>'
        css += f'''#{k}:checked~.tabs [for="{k}"]:before{{opacity:1}}#{k}:focus-visible~.tabs [for="{k}"]{{outline:3px solid var(--rust)}}#{k}:checked~.panels .{k}{{opacity:1;visibility:visible;transition-delay:0s}}'''
        panels += f"""<article class="view {k}"><small>{h["n"]} people · {h["diseases"]} cancer types</small>
{rail(h["same"], "Same method", name + " blood")}
{rail(h["cross"], "Different method", "Exome blood")}
<div class="axis"><span>More error</span><span>Zero</span><span>Less error</span></div></article>"""
        s = d[k]["frozen"]
        swap += f"<tr><td>{name}</td><td>{pct(-s['gain'])}</td><td>{ci([-s['refit'][1], -s['refit'][0]])}</td></tr>"
    for k, label in [
        ("G", "Whole genome"),
        ("L", "Low-pass"),
        ("additional", "Other donors"),
    ]:
        m = d[k]["disagreement"]["mean"]
        cards += f'<div class="tile"><small>{label}</small><b>{pct(m["gain"])}</b><div class="ci">{ci(m["refit"])}</div></div>'
    v = final["disagreement"]["over"]["mean"]
    r = t["outcomes"]["added"]
    vals = {
        "switch": css,
        "cards": cards,
        "swap": "<table><thead><tr><th>Tumor method</th><th>Extra error</th><th>95% interval</th></tr></thead><tbody>"
        + swap
        + "</tbody></table>",
        "experiment": inputs
        + f'<div class="tabs">{labels}</div><div class="instrument panels">{panels}</div>',
        "final": f"<b>The final check was inconclusive.</b> Among {final['n']} previously excluded donors, improvement was {pct(v['gain'])} ({ci(v['refit'])}). This smaller test used the average comparison reading alone as its baseline.",
        "tissue": f"We took a fixed weight from a GTEx model and added a blood measurement to a model of non-tumor tissue. Across {t['n']} people, error fell by {r['gain']:.2f}% relative to using age, sex and tumor content. The disease-level interval ran from {ci(r['jackknife'])}.",
    }
    page = (HERE / "layout.html").read_text()
    for k, v in vals.items():
        page = page.replace("%%" + k + "%%", v)
    if "%%" in page:
        raise ValueError("missing content")
    return page


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    out = HERE / "demo.html"
    if p.parse_args().check:
        if out.read_text() != render():
            raise SystemExit("demo changed")
        print("Demo verified.")
    else:
        out.write_text(render())
