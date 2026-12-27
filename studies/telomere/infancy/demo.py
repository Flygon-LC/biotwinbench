"""Create an offline timing experiment from aggregate forecast errors."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    r = json.loads((HERE / "path.json").read_text())["main"]
    s = json.loads((HERE / "results.json").read_text())["steps"]
    if r["n"] != 16:
        raise ValueError("Unexpected count")
    a, b = r["indices"]["forecast"]
    y, z = r["indices"]["observed"]
    total = sum(s[:2])
    origin = r["fractions"]["original"]
    mse = r["paths"]["original"]["mse"]

    def at(f):
        delta = (f - origin) * total
        return a * math.exp(delta), mse + delta * r["first_error"] + delta**2 / 2

    for k, v in r["grid"].items():
        if abs(at(float(k) / 100)[1] - v) > 2e-6:
            raise ValueError("Timing grid mismatch")
    constant = r["fractions"]["constant"]
    mid, error = at(constant)
    if abs(error - r["paths"]["constant"]["mse"]) > 2e-6:
        raise ValueError("Duration mismatch")
    values = {
        "origin": origin,
        "constant": constant,
        "mse": mse,
        "total": total,
        "bias": r["first_error"],
        "mid": a,
    }
    fields = {
        "data": json.dumps(values),
        "observed": f"{y:.1f}",
        "end": f"{z:.1f}",
        "final": f"{b:.1f}",
        "mid": f"{a:.1f}",
        "observedY": f"{(105 - y) * 5:.3f}",
        "endY": f"{(105 - z) * 5:.3f}",
        "midY": f"{(105 - a) * 5:.3f}",
        "finalY": f"{(105 - b) * 5:.3f}",
        "error": f"{mse:.4f}",
        "constant": f"{mid:.1f}",
        "constantError": f"{error:.4f}",
        "share": f"{origin:.3%}".rstrip("%"),
    }
    template = (HERE / "layout.html").read_text()
    for k, v in fields.items():
        template = template.replace("{{" + k + "}}", v)
    if "{{" in template:
        raise ValueError("Missing field")
    return template


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    text = build()
    if p.parse_args().check:
        if (HERE / "demo.html").read_text() != text:
            raise SystemExit("Demo mismatch")
        print("Timing demo matched.")
    else:
        (HERE / "demo.html").write_text(text)
