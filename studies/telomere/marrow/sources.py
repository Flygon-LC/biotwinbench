"""Read published aggregate outcomes only. Never synthesize individual records."""

import re
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import numpy as np
from scipy.stats import fisher_exact


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(page):
    return " ".join(page.extract_text().split())


def _bars(im, centers, top, bottom, denominators, threshold=200):
    """Measure the start of a solid fill, ignoring thin grid lines and error bars."""
    a = np.asarray(im.convert("L"))
    counts, rates = [], []
    for x, n in zip(centers, denominators, strict=True):
        shadow = np.median(a[top:bottom, x - 28 : x + 29], axis=1)
        run = np.convolve((shadow < threshold).astype(int), np.ones(12), "valid")
        edges = np.flatnonzero(run == 12)
        _require(len(edges) > 0, "Missing chart fill")
        rate = 1 - int(edges[0]) / (bottom - top)
        # A count must reproduce the fill boundary within three pixels.
        options = [k for k in range(n + 1) if abs(rate - k / n) * (bottom - top) <= 3]
        _require(len(options) == 1, "Chart does not identify a unique integer")
        counts.append(options[0])
        rates.append(rate)
    return counts, rates


def _japan(path):
    # Sakaguchi et al. doi:10.3324/haematol.2013.091165, pp. 1313–1315.
    # https://haematologica.org/article/download/7110/42750
    from pypdf import PdfReader

    pdf = PdfReader(path)
    size = re.search(
        r"Overall, (\d+) of (\d+) patients .*?responded to IST at six months",
        _text(pdf.pages[1]),
    )
    _require(size is not None, "Missing Sakaguchi totals")
    yes, total = map(int, size.groups())
    _require((total, yes) == (64, 33), "Unexpected Sakaguchi sample")
    n = [total // 4] * 4
    p = pdf.pages[3]
    im = p.images[0].image
    _require(
        im.size == (1772, 735) and "3 months 6 months" in _text(p), "Figure 2 changed"
    )
    # Four equally sized quartiles per time. The lightest bar is nearly white.
    counts, _ = _bars(im, [195, 287, 380, 470, 700, 790, 882, 975], 66, 638, n * 2, 248)
    rates = re.search(
        r"response rates at six months were ([\d.]+)% in the first .*? ([\d.]+)% in the second, "
        r"([\d.]+)% in the third, and ([\d.]+)% in the fourth",
        _text(pdf.pages[2]),
    )
    _require(rates is not None, "Missing published six-month rates")
    _require(
        sum(counts[4:]) == yes
        and np.allclose(
            np.array(list(map(float, rates.groups()))),
            100 * np.array(counts[4:]) / n,
            atol=0.05001,
        ),
        "Sakaguchi chart and text disagree",
    )
    return {"n": n, "y3": counts[:4], "y6": counts[4:]}


def _nih(path):
    # Scheinberg et al. doi:10.1001/jama.2010.1376, Table 1 and Results.
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC3721502/
    doc = ElementTree.parse(path)

    def text(node):
        return " ".join("".join(node.itertext()).split())

    tables = [t for t in doc.iter("table-wrap") if t.findtext("label") == "Table 1"]
    _require(len(tables) == 1, "Expected one NIH Table 1")
    table = tables[0]
    heads = [text(c) for c in table.find(".//thead/tr")]
    _require(
        heads[2:6] == ["1st Quartile", "2nd Quartile", "3rd Quartile", "4th Quartile"],
        "NIH quartile order",
    )
    rows = [[text(c) for c in tr] for tr in table.findall(".//tbody/tr")]

    def marginal(name):
        (row,) = (r for r in rows if r[0] == name)
        # N(%), mean, SD columns for all patients, then for each quartile.
        counts = [int(row[j].split("(")[0]) for j in (1, 4, 7, 10, 13)]
        _require(sum(counts[1:]) == counts[0], "Inconsistent NIH marginal")
        return np.array(counts[1:])

    n, male, female, low = (
        marginal(k) for k in ["Total", "Male", "Female", "ANC < 200"]
    )
    regimen = np.stack(
        [
            marginal(k)
            for k in [
                "Horse ATG/CsA",
                "Horse ATG/CsA/MMF",
                "Horse ATG/CsA/Rapa",
                "Rabbit ATG/CsA",
            ]
        ]
    )
    _require(
        np.array_equal(male + female, n)
        and np.array_equal(regimen.sum(0), n)
        and np.all((low >= 0) & (low <= n)),
        "NIH Table 1 totals",
    )
    body = " ".join(text(p) for p in doc.iter("p"))
    _require("was determined at six months" in body, "NIH time horizon")
    match = re.search(
        r"response rates of ([\d.]+)%, ([\d.]+)%, ([\d.]+)%, and ([\d.]+)% in the first \(n=(\d+)\), "
        r"second \(n=(\d+)\), third \(n=(\d+)\), and fourth quartiles",
        body,
    )
    _require(
        match is not None and list(map(int, match.groups()[4:])) == n[:3].tolist(),
        "NIH rates and denominators",
    )
    y6 = []
    for value, size in zip(match.groups()[:4], n):
        error = 0.05 if "." in value else 0.5
        possible = [
            k
            for k in range(int(size) + 1)
            if abs(100 * k / size - float(value)) <= error
        ]
        _require(len(possible) == 1, "Ambiguous NIH rate")
        y6.append(possible[0])
    _require(
        sum(y6) == 104 and "One hundred four (57%) patients responded" in body,
        "NIH response total",
    )
    return {
        "n": n.tolist(),
        "y6": y6,
        "male": male.tolist(),
        "female": female.tolist(),
        "anc_lt200": low.tolist(),
        "anc_ge200": (n - low).tolist(),
        "regimen": regimen.tolist(),
    }


def _narita(path):
    # Narita et al. doi:10.3324/haematol.2015.132530, Tables 1–2, Figures 1–3.
    # https://haematologica.org/article/download/7582/48145
    # PNH negative then positive by row, shorter then longer TL by column.
    # The cohort includes 63 children from Sakaguchi. No cross-study linkage.
    from pypdf import PdfReader

    pdf = PdfReader(path)
    methods, table, results = map(_text, pdf.pages[1:4])
    _require("44 and 63 patients described by Yoshida" in methods, "Overlap statement")
    _require(
        "−1.21 SD" in methods and "<-1.0 SD" in results, "Check cutoff discrepancy"
    )
    totals = re.search(r"\(n=(\d+)\) \(n=(\d+)\) \(n=(\d+)\) Age,", table)
    pnh = re.search(
        r"Minor PNH population, n \(%\) (\d+) \(42\) (\d+) \(60\) (\d+) \(21\)", table
    )
    tl = re.search(r"assigned (\d+) patients \(46%\) to the shorter TL group", table)
    both = re.search(
        r"shorter TL \(<−1.21 SD\) n=(\d+)\).*?longer TL, n=(\d+)\)", results
    )
    _require(all([totals, pnh, tl, both]), "Missing Narita margins")
    total, six, nr = map(int, totals.groups())
    pos, pos6, posnr = map(int, pnh.groups())
    short = int(tl[1])
    poor, good = map(int, both.groups())
    _require(
        total == six + nr == poor + good == 113 and pos == pos6 + posnr == 47,
        "Narita totals",
    )
    transitions = re.search(
        r"Response to IST, at 3 months Yes (\d+) \(42\) (\d+) \(78\) (\d+) \(0\) "
        r"No (\d+) \(58\) (\d+) \(22\) (\d+) \(100\)",
        table,
    )
    _require(transitions is not None, "Missing Narita Table 1 transitions")
    early, kept, lost, waiting, late, neither = map(int, transitions.groups())
    _require(
        early + waiting == total
        and early == kept + lost
        and waiting == late + neither
        and kept + late == six
        and lost == 0,
        "Narita Table 1 transitions",
    )

    fig1 = pdf.pages[3].images[0].image
    fig2 = pdf.pages[4].images[0].image
    _require(
        fig1.size == (1772, 1299) and fig2.size == (915, 807),
        "Narita figure dimensions",
    )
    # Assumption: bar pairs, but not labels or P values, are transposed.
    lt = [short] * 2 + [total - short] * 2
    pn = [total - pos] * 2 + [pos] * 2
    a, ra = _bars(fig1, [345, 433, 652, 740], 332, 1134, lt)
    b, rb = _bars(fig1, [1232, 1320, 1540, 1628], 332, 1135, pn)
    c, _ = _bars(fig2, [223, 297, 483, 557], 91, 711, [poor] * 2 + [good] * 2)
    for j, expected in enumerate([early, six]):
        _require(
            all(v[j] + v[j + 2] == expected for v in (a, b, c)), "Narita chart totals"
        )
    _require(b[3] == pos6 and c[1::2] == [7, 53], "Table 1 or Figure 3 mismatch")
    _require(
        abs(100 * a[1] / short - 33) <= 0.5
        and abs(100 * a[3] / (total - short) - 71) <= 0.51,
        "Narita TL text. The printed 71% is just above ordinary rounding for 43/61.",
    )

    def cells(all_count, neg_count, short_count, poor_count):
        other = all_count - neg_count - short_count + poor_count
        return np.array(
            [[poor_count, neg_count - poor_count], [short_count - poor_count, other]]
        )

    n = cells(total, total - pos, short, poor)
    y3, y6 = [cells(s, b[j], a[j], c[j]) for j, s in enumerate([early, six])]
    _require(np.all((0 <= y3) & (y3 <= y6) & (y6 <= n)), "Impossible Narita cells")

    def marginal(y, axis):
        return np.column_stack((y.sum(axis), (n - y).sum(axis)))

    p_pnh, p_tl = (fisher_exact(marginal(y3, axis)).pvalue for axis in [1, 0])
    or_pnh, or_tl = (1 / fisher_exact(marginal(y6, axis)).statistic for axis in [1, 0])
    _require(round(p_pnh, 3) == 0.020 and p_tl < 0.001, "Figure 1 annotations")
    _require(
        round(or_pnh, 2) == 5.73 and round(or_tl, 2) == 4.92, "Table 2 univariate odds"
    )
    literal = [
        sum(round(p * size) for p, size in zip(r[1::2], sizes[1::2]))
        for r, sizes in [(ra, pn), (rb, lt)]
    ]
    _require(all(t != six for t in literal), "Expected original bar-label discrepancy")
    return {
        "table1": {"three_yes": [kept, lost], "three_no": [late, neither]},
        "figure2": {"n": [poor, good], "y3": c[0::2], "y6": c[1::2]},
        "transposed_figure1": {"n": n.tolist(), "y3": y3.tolist(), "y6": y6.tolist()},
        "checks": {
            "literal_rounded_six_month_totals": literal,
            "pnh_three_month_fisher_p": float(p_pnh),
            "tl_three_month_fisher_p": float(p_tl),
            "pnh_six_month_odds_ratio": float(or_pnh),
            "tl_six_month_odds_ratio": float(or_tl),
            "only_late": int((y6 - y3).sum()),
            "overlap_sakaguchi": 63,
        },
    }


FILES = {
    "7110.pdf": (
        "https://haematologica.org/article/download/7110/42750",
        "97351c0171a71d893f2c4eb4d16130296def718e4f95c27c49f496c05c4caa9f",
    ),
    "7582.pdf": (
        "https://haematologica.org/article/download/7582/48145",
        "adb6d7326d1ce3817435baeed0c4c4b52cd72fa0486835d4176968ba98017412",
    ),
    "nih.xml": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC3721502.1/PMC3721502.1.xml",
        "38ae23a29fddbdc2a2caf08cba5f468699a3ccb57c6c6d02538b37381f1ff6ba",
    ),
}


def verify(root, fetch=False):
    root = Path(root).expanduser().resolve()
    _require(
        not root.is_relative_to(Path(__file__).resolve().parents[3]),
        "Use an external source folder",
    )
    if fetch:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, (url, digest) in FILES.items():
        path = root / name
        _require(not path.is_symlink(), f"Symlink in cache for {name}")
        if fetch and not path.exists():
            request = Request(
                url,
                headers={
                    "User-Agent": "BioTwinBench public research replay (+https://github.com/Flygon-LC/biotwinbench)"
                },
            )
            with urlopen(request, timeout=90) as response:
                data = response.read(2_000_000)
            _require(sha256(data).hexdigest() == digest, f"Changed download {name}")
            with path.open("xb") as f:
                f.write(data)
        _require(
            sha256(path.read_bytes()).hexdigest() == digest, f"Changed source {name}"
        )
    return root


def analyze(root: Path, fetch=False) -> dict:
    """Ascending TL quartiles in Japan and NIH. Narita rows PNH−/+, columns short/long."""
    root = verify(root, fetch)
    return {
        "japan": _japan(root / "7110.pdf"),
        "nih": _nih(root / "nih.xml"),
        "narita": _narita(root / "7582.pdf"),
    }
