"""Build VisionBioBench and round-trip each task through an independent PNG reader."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from biotwinbench.grader import grade_submission, grade_task
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict

OUT = ROOT / "benchmarks" / "vision_bio"
PNG = b"\x89PNG\r\n\x1a\n"
SCOPE = "synthetic-benchmark-data"


def encode(rgb):
    def chunk(name, body):
        return (struct.pack(">I", len(body)) + name + body
                + struct.pack(">I", zlib.crc32(name + body)))

    h, w, channels = rgb.shape
    assert channels == 3 and rgb.dtype == np.uint8
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\0" + row.tobytes() for row in rgb)
    return PNG + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scanlines, 6)) + chunk(b"IEND", b"")


def decode(raw):
    """Accept only the three expected chunks and unfiltered 8-bit RGB rows."""
    assert raw.startswith(PNG)
    pos = len(PNG)
    chunks = {}
    for expected in (b"IHDR", b"IDAT", b"IEND"):
        n, tag = struct.unpack_from(">I4s", raw, pos)
        assert tag == expected
        body = raw[pos + 8:pos + 8 + n]
        assert zlib.crc32(tag + body) == struct.unpack_from(">I", raw, pos + 8 + n)[0]
        chunks[tag] = body
        pos += 12 + n
    assert pos == len(raw) and not chunks[b"IEND"]
    w, h, *fmt = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert fmt == [8, 2, 0, 0, 0]
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(h, 3*w + 1)
    assert not rows[:, 0].any()
    return rows[:, 1:].reshape(h, w, 3)


# Five columns, least significant bit at the top of the seven-pixel cell.
FONT = dict(zip(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    """3e5149453e 00427f4000 4261514946 2141454b31 1814127f10
       2745454539 3c4a494930 0171090503 3649494936 064949291e
       7e1111117e 7f49494936 3e41414122 7f4141221c 7f49494941 7f09090901
       3e4141497a 7f0808087f 00417f4100 2040413f01 7f08142241 7f40404040
       7f020c027f 7f0408107f 3e4141413e 7f09090906 3e4151215e 7f09192946
       4649494931 01017f0101 3f4040403f 1f2040201f 3f4038403f 6314081463
       0708700807 6151494543""".split()
))
FONT.update(dict(zip(
    " _./+()abgiklmnoprstu",
    """0000000000 4040404040 0060600000 2010080402 08083e0808 001c224100 0041221c00
       2054545478 7f48444438 0c5252523e 00447d4000 7f10284400 00417f4000
       7c04180478 7c08040478 3844444438 7c14141408 7c08040408 4854545420
       043f444020 3c4040207c""".split()
)))
INK = (29, 44, 65)
PAPER = (255, 255, 255)


def label(im, x, y, s, color=INK, size=2, vertical=False):
    bits = [b for c in s for b in (*bytes.fromhex(FONT[c]), 0)]
    mask = (np.array(bits[:-1]) >> np.arange(7)[:, None]) & 1
    mask = np.kron(mask, np.ones((size, size), bool)).astype(bool)
    if vertical:
        mask = np.rot90(mask)
    h, w = mask.shape
    top, left = y - h//2, x - w//2
    im[top:top+h, left:left+w][mask] = color


def scale_bar(im, x, y, width, units):
    im[y-2:y+2, x-width//2:x+width//2] = PAPER
    label(im, x, y-15, units, PAPER)


def camera(im, rng):
    # Sum of uniforms approximates zero-mean shot noise with intensity-dependent variance.
    noise = sum(rng.random(im.shape) - .5 for _ in range(4))
    return np.clip(np.rint(im + noise * np.sqrt(im + 12)), 0, 255).astype(np.uint8)


def spot(im, x, y, sigma, rgb):
    r = math.ceil(4*sigma)
    box = np.s_[round(y)-r:round(y)+r+1, round(x)-r:round(x)+r+1]
    yy, xx = np.mgrid[box]
    psf = np.exp(-((xx-x)**2 + (yy-y)**2)/(2*sigma**2))
    if rgb[0] > 200 or rgb[1] > 200:
        im[box][..., 2] *= 1 - .88*psf
    if rgb[0] > 200:
        im[box][..., 1] *= 1 - .8*psf
    im[box] += psf[..., None] * rgb


def metaphase(rng):
    im = np.full((540, 720, 3), (4, 6, 17), float)
    # One body per entry. Angles are measured from the long image axis.
    bodies = [
        (61, 69, 71, 63), (183, 65, 96, -26), (316, 80, 74, 106),
        (459, 68, 145, 14), (618, 65, 77, -49),
        (86, 202, 119, -36), (215, 188, 68, 73), (344, 203, 114, 36),
        (491, 192, 80, 120), (640, 201, 147, 82),
        (66, 344, 78, 109), (202, 326, 138, 22), (338, 321, 66, -54),
        (458, 313, 92, 62), (580, 344, 83, 8),
        (96, 462, 99, 29), (235, 463, 70, -45), (358, 451, 93, 77),
        (492, 442, 111, -43), (643, 438, 68, 33),
    ]
    fused = {3, 9, 11}
    missing = {(0, 0), (4, 1), (7, 2), (7, 3), (12, 1), (15, 2), (18, 3)}
    split = {(2, 3), (5, 0), (8, 1), (14, 2), (17, 1)}
    for i, (x, y, length, angle) in enumerate(bodies):
        rad = math.radians(angle)
        c, s = math.cos(rad), math.sin(rad)
        half = length / 2
        bend = rng.uniform(-5, 5)
        pinch = rng.uniform(-.32, .2)
        r = int(half + 23)
        box = np.s_[max(0, y-r):min(540, y+r), max(0, x-r):min(720, x+r)]
        yy, xx = np.mgrid[box]
        u = (xx-x)*c + (yy-y)*s
        v = (yy-y)*c - (xx-x)*s
        t = u/half
        d = abs(t)-.54 if i in fused else t-pinch
        neck = np.exp(-.5*(d*half/7)**2)
        sep = 6.5 + 3.8*t**2 - 4.6*neck
        width = 5.9 - 1.85*neck
        lateral = abs(v-bend*(1-t**2)) - sep
        radius = np.sqrt(lateral**2 + np.maximum(abs(u)-half, 0)**2)
        stain = np.exp(-.5*(radius/width)**2)
        stain *= .89 + .07*np.sin(.48*u) + .04*np.sin(.85*v+.25*u)
        im[box] += stain[..., None]*(53, 104, 238)
        for j in range(4):
            side = (-1, 1)[j//2]
            across = (-1, 1)[j % 2]*10.3
            for offset in (() if (i, j) in missing else
                           (-5, 5) if (i, j) in split else (0,)):
                along = side*(half + offset)
                spot(im, x+c*along-s*across, y+s*along+c*across, 2.05, (40, 285, 34))
        if i in fused:
            for across in (-6.5, 0, 6.5):
                spot(im, x-s*(across+bend), y+c*(across+bend), 2.7, (40, 222, 18))
    rgb = camera(im, rng)
    scale_bar(rgb, 654, 521, 78, "5 um")
    n = len(bodies)
    return rgb, dict(n_chromosomes=n, n_dicentric_fusions=len(fused),
                     n_signal_free_ends=len(missing), n_fragile_ends=len(split),
                     sfe_fraction=len(missing)/(4*n)), "telomere_crisis_high_fusion"


def senescence(rng):
    im = np.full((420, 760, 3), (5, 7, 19), float)
    values = {}
    pooled = []
    for panel, (field, positives) in enumerate([
        ("untreated", [5, 4, 6, 4, 3, 5, 4, 6, 3, 5, 4, 5]),
        ("senolytic", [3, 5, 6]),
    ]):
        # Equal numbers of viable negatives in the two independent fields.
        cells = [(n, True) for n in positives] + [(0, False)]*11 + [(3, False), (4, False)]
        rng.shuffle(cells)
        sites = rng.permutation(25)[:len(cells)]
        for site, (n, halo) in zip(sites, cells):
            x = int(panel*380 + 39 + site%5*75 + rng.integers(-9, 10))
            y = int(72 + site//5*69 + rng.integers(-7, 8))
            box = np.s_[y-29:y+30, x-29:x+30]
            yy, xx = np.mgrid[box]
            a = rng.uniform(0, 2*math.pi)
            c, s = math.cos(a), math.sin(a)
            u = c*(xx-x)+s*(yy-y)
            v = c*(yy-y)-s*(xx-x)
            radius = np.sqrt((u/1.17)**2 + v**2)
            radius += .6*np.cos(.3*u+.18*v)
            nucleus = 1/(1+np.exp((radius-rng.uniform(13, 15))/1.15))
            grain = rng.uniform(.83, 1.12, radius.shape)
            im[box] += (nucleus*grain)[..., None]*(42, 82, 218)
            if halo:
                ring = np.exp(-.5*((radius-19)/3.4)**2) * grain * (1+.19*np.cos(.36*u))
                im[box] += ring[..., None]*(0, 181, 105)
            for j in range(n):
                theta = a + 2*math.pi*j/n + rng.uniform(-.12, .12)
                dist = rng.uniform(7.4, 9.3)
                spot(im, x+dist*math.cos(theta), y+dist*math.sin(theta), 1.55, (315, 5, 0))
        values[field+"_nuclei"] = len(cells)
        values[field+"_senescent_count"] = len(positives)
        pooled.extend(positives)
    values["mean_gh2ax_foci_senescent"] = sum(pooled)/len(pooled)
    values["senescent_clearance_fraction"] = 1-values["senolytic_senescent_count"]/values["untreated_senescent_count"]
    rgb = camera(im, rng)
    rgb[:, 378:382] = PAPER
    for x, field in [(190, "FIELD_UNTREATED"), (570, "FIELD_SENOLYTIC")]:
        label(rgb, x, 18, field, PAPER)
        scale_bar(rgb, x+136, 405, 56, "20 um")
    return rgb, values, "selective_senolytic_clearance"


def gel(rng, alkaline):
    h = 540 if alkaline else 560
    if alkaline:
        ladder = [50, 20, 10, 5, 2, 1]
        lanes = ["G_WT", "G_M644G", "G_RNASEH2B_KO", "G_DOUBLE"]
        # (peak kb, migration SD in pixels, amplitude)
        peaks = [[(42, 6, 1)], [(33, 10, 1)], [(6.6, 43, 1)], [(2.25, 39, 1)]]
    else:
        ladder = [20, 15, 10, 7, 5, 3, 2]
        lanes = ["LANE_A", "LANE_B", "LANE_C", "LANE_D"]
        peaks = [[(10.6, 33, 1)], [(5.7, 37, 1)],
                 [(14.5, 56, .95), (7.8, 81, .75), (3.9, 47, .38)], [(3.25, 28, 1)]]

    def position(kb):
        return 83 + (h-145)*math.log10(ladder[0]/kb)/math.log10(ladder[0]/ladder[-1])

    yy, xx = np.ogrid[:h, :680]
    background = 240 + 3*np.sin(xx/41) + 1.5*np.cos(yy/35)
    plate = background + rng.uniform(-5, 5, background.shape)
    centers = [98, 215, 328, 467, 607]
    values = {}
    for i, (center, lane) in enumerate(zip(centers, ["LADDER"] + lanes)):
        dx = xx-center
        width = np.exp(-.5*(dx/35)**10)
        if not i:
            profile = sum(np.exp(-.5*((yy-position(k))/2.2)**2) for k in ladder)
        else:
            profile = sum(amp*np.exp(-.5*((yy-position(kb))/sd)**2)
                          for kb, sd, amp in peaks[i-1])
            profile /= profile.max()
            # Reference quantiles integrate the ideal migration density before camera noise.
            profile[:47] = profile[-14:] = 0
            cdf = np.cumsum(profile)
            yq = np.interp([.25, .5, .75], (cdf-.5*profile[:, 0])/cdf[-1], yy[:, 0])
            high, median, low = ladder[0]*(ladder[-1]/ladder[0])**((yq-83)/(h-145))
            if alkaline:
                values[lane+"_median_kb"] = float(median)
                values[lane+"_rNMPs_per_Mb"] = float(1000/median-1000/values["G_WT_median_kb"])
            else:
                values[lane+"_median_trf_kb"] = float(median)
                if lane == "LANE_C":
                    values["iqr_kb"] = float(high-low)
        texture = rng.uniform(.94, 1.06, (1, 680))*rng.uniform(.97, 1.03, (h, 1))
        plate -= (198 if not i else 169)*width*profile*texture
    rgb = np.repeat(np.clip(np.rint(plate), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    rgb[:47] = rgb[-14:] = PAPER
    rgb[:, :51] = rgb[:, -14:] = PAPER
    for x, name in zip(centers, ["LADDER"]+lanes):
        label(rgb, x, 24, name)
    label(rgb, 23, 24, "kb")
    for k in ladder:
        label(rgb, 24, round(position(k)), str(k))
    return rgb, values, "G_DOUBLE" if alkaline else "LANE_C_ALT"


BLUE, RED = (28, 94, 207), (210, 49, 63)
GREEN, ORANGE = (0, 137, 98), (225, 119, 9)


def stroke(im, points, color, radius=1.85):
    """Rasterize an antialiased polyline with round end caps in a local mask."""
    points = np.asarray(points, float)
    x0, y0 = np.maximum(0, np.floor(points.min(axis=0)-radius-1).astype(int))
    x1, y1 = np.ceil(points.max(axis=0)+radius+2).astype(int)
    box = im[y0:y1, x0:x1]
    alpha = np.zeros(box.shape[:2])
    points -= (x0, y0)
    for (x, y), (u, v) in zip(points, points[1:]):
        left, top = max(0, int(min(x, u)-radius-1)), max(0, int(min(y, v)-radius-1))
        region = np.s_[top:min(len(box), int(max(y, v)+radius+2)),
                       left:min(box.shape[1], int(max(x, u)+radius+2))]
        yy, xx = np.mgrid[region]
        dx, dy = u-x, v-y
        t = np.clip(((xx-x)*dx + (yy-y)*dy)/max(dx*dx+dy*dy, 1e-10), 0, 1)
        dist = np.sqrt((xx-x-t*dx)**2 + (yy-y-t*dy)**2)
        alpha[region] = np.maximum(alpha[region], np.clip(radius+.5-dist, 0, 1))
    a = alpha[..., None]
    box[:] = np.rint(box*(1-a) + color*a)


def axes(im, rect, xs, ys, xlabel, ylabel):
    left, top, right, bottom = rect
    grid = (211, 220, 231)

    def xy(x, y):
        return (left+(x-xs[0])*(right-left)/(xs[-1]-xs[0]),
                bottom-(y-ys[0])*(bottom-top)/(ys[-1]-ys[0]))

    for tick in xs:
        x = round(xy(tick, 0)[0])
        im[top:bottom, x] = grid
        im[bottom:bottom+6, x:x+2] = INK
        label(im, x, bottom+20, str(tick))
    for tick in ys:
        y = round(xy(0, tick)[1])
        im[y, left:right+1] = grid
        im[y:y+2, left-6:left] = INK
        label(im, left-29, y, str(tick))
    im[top:bottom+1, left-1:left+1] = INK
    im[bottom:bottom+2, left:right+1] = INK
    label(im, (left+right)//2, bottom+49, xlabel)
    label(im, left-61, (top+bottom)//2, ylabel, vertical=True)
    return xy


def legend(im, x, y, name, color):
    stroke(im, [(x, y), (x+28, y)], color, 2.2)
    label(im, x+40+6*len(name), y, name)


def cardiac(rng):
    im = np.full((420, 840, 3), 255, np.uint8)
    pv = axes(im, (80, 56, 395, 354), range(20, 161, 20), range(0, 181, 20),
              "LV VOLUME (mL)", "LV PRESSURE (mmHg)")
    ao = axes(im, (496, 56, 814, 354), [0.0, .2, .4, .6, .8, 1.0], range(40, 181, 20),
              "TIME (s)", "AORTIC PRESSURE (mmHg)")
    values = {}
    for i, (group, color, esv, edv, edp, sbp, dbp) in enumerate([
        ("young", BLUE, 50, 125, 9, 121, 78), ("aged", RED, 59, 140, 22, 161, 72)
    ]):
        legend(im, 214+i*230, 24, "COHORT_"+group.upper(), color)
        sv = edv-esv
        values.update({group+"_"+k: v for k, v in dict(
            esv_ml=esv, edv_ml=edv, sv_ml=sv, ef_pct=100*sv/edv, lvedp_mmhg=edp,
            sbp_mmhg=sbp, dbp_mmhg=dbp, pp_mmhg=sbp-dbp).items()})
        t = np.linspace(0, 1, 101)
        p0 = 3+4*i
        k = rng.uniform(3.4, 4.0)
        filling = p0+(edp-p0)*np.expm1(k*t)/math.expm1(k)
        ejection = dbp+(sbp-dbp)*(1-((t-.59)/.59)**2)
        loop = [pv(esv+sv*u, p) for u, p in zip(t, filling)]
        loop.extend(pv(edv-sv*u, p) for u, p in zip(t, ejection))
        stroke(im, loop+[loop[0]], color)
        stroke(im, [pv(edv, edp)]*2, color, 5)
        wave = []
        for u in np.linspace(0, 1, 321):
            if u < .15:
                height = .5-.5*math.cos(math.pi*u/.15)
            elif u < .38:
                height = 1-.43*((u-.15)/.23)**1.5
            else:
                height = .57*math.expm1(3*(1-u))/math.expm1(1.86)
            height -= .10*math.exp(-((u-.37)/.014)**2)
            wave.append(ao(u, dbp+(sbp-dbp)*height))
        stroke(im, wave, color)
    return im, values, "aged_hfpef_preserved_ef_diastolic_stiffening"


def seahorse(rng):
    im = np.full((440, 760, 3), 255, np.uint8)
    xy = axes(im, (89, 74, 726, 374), range(0, 91, 10), range(0, 141, 20),
              "TIME (min)", "OCR (pmol/min)")
    for t, name in [(20, "OLIGO"), (45, "FCCP"), (70, "ROT+AA")]:
        x = round(xy(t, 0)[0])
        label(im, x, 53, name)
        for y in range(74, 374, 12):
            im[y:y+6, x-1:x+1] = (115, 124, 140)
    times = [2, 7, 12, 17, 23, 29, 35, 41, 47, 53, 59, 65, 73, 78, 83, 88]
    means = []
    for i, (color, phases) in enumerate([
        (BLUE, [86, 42, 122, 15]), (GREEN, [78, 34, 112, 10]),
        (ORANGE, [69, 26, 101, 5]), (RED, [94, 50, 132, 20])
    ]):
        legend(im, 67+170*i, 20, f"WELL_{i+1}", color)
        samples = np.repeat(phases, 4) + rng.integers(-1, 2, len(times))
        if i == 3:
            samples[8:10] = [1, 1]
        else:
            means.append(samples.reshape(4, 4).mean(axis=1))
        points = [xy(t, y) for t, y in zip(times, samples)]
        stroke(im, points, color, 1.55)
        for point in points:
            stroke(im, [point, point], color, 4)
    b, o, f, r = map(float, np.mean(means, axis=0))
    return im, dict(corrupted_well_index=4, basal_ocr=b-r, atp_linked_ocr=b-o,
                    proton_leak_ocr=o-r, maximal_ocr=f-r,
                    spare_respiratory_capacity=f-b), "well_4_bubble_artifact_excluded"


# Blind readers. Inputs are PNG bytes only. Axis ranges, ladder sizes, colors,
# field order and scoring conventions are public in the respective prompts.
def components(mask, minimum):
    """Eight-connected components in (row, column) coordinates."""
    work = np.pad(mask, 1)
    for y, x in zip(*np.nonzero(work)):
        if not work[y, x]:
            continue
        work[y, x] = False
        pixels = [(int(y), int(x))]
        for row, col in pixels:
            for r in range(row-1, row+2):
                for c in range(col-1, col+2):
                    if work[r, c]:
                        work[r, c] = False
                        pixels.append((r, c))
        if len(pixels) >= minimum:
            yield np.asarray(pixels)-1


def read_metaphase(raw):
    r, g, b = decode(raw).astype(int).transpose(2, 0, 1)
    bodies = list(components((b > 72) & (b > r+40), 300))
    green = list(components((g > 198) & (g > r+90), 6))
    foci = [[] for _ in bodies]
    for dot in green:
        pt = dot.mean(axis=0)
        nearest = min(range(len(bodies)), key=lambda i: ((bodies[i]-pt)**2).sum(axis=1).min())
        foci[nearest].append(pt)

    fused = lost = fragile = 0
    for body, dots in zip(bodies, foci):
        axis = np.linalg.eigh(np.cov(body.T))[1][:, -1]
        lo, hi = np.percentile(body @ axis, [1, 99])
        ends = [p for p in dots if abs(p @ axis - (hi+lo)/2) > (hi-lo)/4]
        fused += int(len(dots) > len(ends))
        # Split doublets are closer to one another than opposing sister tips.
        pairs = sum(math.dist(p, q) < 14 for i, p in enumerate(ends) for q in ends[:i])
        fragile += pairs
        lost += 4 - (len(ends)-pairs)
    n = len(bodies)
    label = "telomere_crisis_high_fusion" if fused/n >= .1 else "stable_shelterin_intact"
    return dict(n_chromosomes=n, n_dicentric_fusions=fused, n_signal_free_ends=lost,
                n_fragile_ends=fragile, sfe_fraction=lost/(4*n)), label


def read_fields(raw):
    r, g, b = decode(raw).astype(int).transpose(2, 0, 1)
    mid = np.argmax((r > 240).sum(axis=0))
    nuclei = list(components((b > 120) & (b > g+40), 200))
    positive = [[], []]
    counts = [0, 0]
    for nucleus in nuclei:
        y, x = np.rint(nucleus.mean(axis=0)).astype(int)
        panel = int(x > mid)
        counts[panel] += 1
        box = np.s_[y-25:y+26, x-25:x+26]
        if ((g[box] > 135) & (g[box] > r[box]+70)).sum() < 120:
            continue
        n = len(list(components(r[y-14:y+15, x-14:x+15] > 160, 4)))
        if n >= 3:
            positive[panel].append(n)
    a, b = map(len, positive)
    selective = b < a and counts[0]-a == counts[1]-b
    return dict(untreated_nuclei=counts[0], untreated_senescent_count=a,
                senolytic_nuclei=counts[1], senolytic_senescent_count=b,
                senescent_clearance_fraction=1-b/a,
                mean_gh2ax_foci_senescent=float(np.mean(positive[0]+positive[1]))), (
                    "selective_senolytic_clearance" if selective else "nonspecific_cytotoxicity")


def runs(mask):
    indices = np.flatnonzero(mask)
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)


def measure_gel(raw, ladder):
    gray = decode(raw).mean(axis=2)
    gel = gray[(gray < 252).mean(axis=1) > .7]
    # Remove the size axis and detect lanes from their darkest rows.
    sample = gel[:, (gel < 252).mean(axis=0) > .9]
    centers = [round(cols.mean()) for cols in runs(sample.min(axis=0) < 140) if len(cols) > 8]
    assert len(centers) == 5
    standard = sample[:, centers[0]-20:centers[0]+21].mean(axis=1)
    bands = [np.average(rows, weights=240-standard[rows]) for rows in runs(standard < 210)]
    slope, intercept = np.polyfit(bands, np.log10(ladder), 1)
    assert np.max(abs(10**np.polyval([slope, intercept], bands)/ladder-1)) < .015
    for center in centers[1:]:
        # Estimate background at each height from the clear strips beside the lane.
        flanks = np.r_[center-47:center-43, center+44:center+48]
        flanks = flanks[(flanks >= 0) & (flanks < sample.shape[1])]
        bg = sample[:, flanks].mean(axis=1)
        signal = bg - sample[:, center-24:center+25].mean(axis=1)
        signal[signal < 5] = 0
        cdf = (signal.cumsum()-.5*signal)/signal.sum()
        y = np.interp([.25, .5, .75], cdf, np.arange(len(signal)))
        q3, median, q1 = 10**(slope*y+intercept)
        yield float(median), float(q3-q1)


def read_trf(raw):
    sizes = list(measure_gel(raw, [20, 15, 10, 7, 5, 3, 2]))
    vals = {"LANE_"+name+"_median_trf_kb": m for name, (m, _) in zip("ABCD", sizes)}
    i = max(range(4), key=lambda k: sizes[k][1])
    vals["iqr_kb"] = sizes[i][1]
    return vals, "LANE_"+"ABCD"[i]+"_ALT"


def read_alkaline(raw):
    sizes = list(measure_gel(raw, [50, 20, 10, 5, 2, 1]))
    values, density = {}, {}
    for name, (m, _) in zip(["G_WT", "G_M644G", "G_RNASEH2B_KO", "G_DOUBLE"], sizes):
        values[name+"_median_kb"] = m
        density[name] = 1000/m - 1000/sizes[0][0]
        values[name+"_rNMPs_per_Mb"] = density[name]
    return values, max(density, key=density.get)


def chart(panel):
    """Find dark axes and far grid edges, then separate the four ink colors."""
    r, g, b = panel.astype(int).transpose(2, 0, 1)
    dark = (r < 100) & (g < 100) & (b < 100)
    grid = (r > 185) & (r < 230) & (b > r) & (b-r < 35)
    left = np.flatnonzero(dark.mean(axis=0) > .5)[-1]
    bottom = np.flatnonzero(dark.mean(axis=1) > .5)[0]
    right = np.flatnonzero(grid.mean(axis=0) > .4)[-1]
    top = np.flatnonzero(grid.mean(axis=1) > .4)[0]
    masks = [(b > r+95) & (b > g+70), (g > r+90) & (g > b+20),
             (r > g+70) & (g > b+70), (r > g+100) & (r > b+100) & (g < b)]
    return [mask[top:bottom+1, left:right+1] for mask in masks]


def marker_centers(mask, radius):
    """Erode strokes to retain centers of filled circular markers."""
    core = mask.copy()
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            if dx*dx+dy*dy <= radius*radius:
                core &= np.roll(mask, (dy, dx), axis=(0, 1))
    return [blob.mean(axis=0) for blob in components(core, 1)]


def read_cardiac(raw):
    loops, waves = map(chart, np.hsplit(decode(raw), 2))
    values = {}
    for i, group in [(0, "young"), (3, "aged")]:
        loop, wave = loops[i], waves[i]
        h, w = loop.shape
        y, x = max(marker_centers(loop, 3), key=lambda p: p[1])
        esv = 20+140*np.flatnonzero(loop.sum(axis=0) > h*.25).min()/(w-1)
        edv = 20+140*x/(w-1)
        edp = 180*(1-y/(h-1))
        pressures = 180-140*np.flatnonzero(wave.any(axis=1))/(len(wave)-1)
        sbp, dbp = max(pressures), min(pressures)
        vals = dict(esv_ml=esv, edv_ml=edv, sv_ml=edv-esv, ef_pct=100*(edv-esv)/edv,
                    lvedp_mmhg=edp, sbp_mmhg=sbp, dbp_mmhg=dbp, pp_mmhg=sbp-dbp)
        values.update({group+"_"+k: float(v) for k, v in vals.items()})
    stiff = values["aged_ef_pct"] >= 50 and values["aged_lvedp_mmhg"] > values["young_lvedp_mmhg"]
    return values, ("aged_hfpef_preserved_ef_diastolic_stiffening" if stiff
                    else "aged_reduced_ef_or_no_stiffening")


def read_ocr(raw):
    rgb = decode(raw)
    masks = chart(rgb)
    h, w = masks[0].shape
    # The injection rules are dashed, neutral gray and darker than the grid.
    r, g, b = rgb.astype(int).transpose(2, 0, 1)
    rules = (r > 95) & (r < 155) & (b-r < 40) & (b > g)
    boundaries = [cols.mean() for cols in runs(rules.sum(axis=0) > h*.3)]
    left = np.flatnonzero(((r < 100) & (b < 100)).sum(axis=0) > h*.65)[-1]
    assert len(boundaries) == 3
    phases, excluded = [], []
    for i, mask in enumerate(masks):
        points = marker_centers(mask, 2)
        # A transient return to the floor followed by recovery within FCCP
        # distinguishes dropout from a low final residual.
        start, end = np.asarray(boundaries[1:])-left
        rows = np.nonzero(mask[:, int(start):int(end)])[0]
        if max(rows) > .96*h and min(rows) < .5*h:
            excluded.append(i+1)
            continue
        groups = [[] for _ in range(4)]
        for y, x in points:
            groups[np.searchsorted(boundaries, x+left)].append(140*(1-y/(h-1)))
        assert all(groups)
        phases.append([np.mean(group) for group in groups])
    bad, = excluded
    baseline, oligo, fccp, resid = map(float, np.mean(phases, axis=0))
    return dict(corrupted_well_index=bad, basal_ocr=baseline-resid,
                atp_linked_ocr=baseline-oligo, proton_leak_ocr=oligo-resid,
                maximal_ocr=fccp-resid, spare_respiratory_capacity=fccp-baseline), (
                    f"well_{bad}_bubble_artifact_excluded")


def bound(key, lo, hi):
    return dict(kind="bounded_range", name="range_"+key, key=key, min=lo, max=hi)


def difference(result, a, b):
    return dict(kind="linear_identity", name="identity_"+result, target=0, tol=1.5,
                terms=[[a, 1], [b, -1], [result, -1]])


def ratio(result, a, b, scale, tol):
    return dict(kind="ratio_identity", name="ratio_"+result, num_key=a, den_key=b,
                result_key=result, scale=scale, tol=tol)


def constraints(number, values):
    absolute, relative, checks = {}, {}, []
    if number == 1:
        absolute = {k: 0.0 for k in values}
        absolute["sfe_fraction"] = .005
        checks = [bound("sfe_fraction", 0, 1),
                  ratio("sfe_fraction", "n_signal_free_ends", "n_chromosomes", .25, .005)]
    elif number == 2:
        relative = {k: .06 for k in values}
        relative["iqr_kb"] = .09
    elif number == 3:
        absolute = {k: 0.0 for k in values}
        absolute.update(senescent_clearance_fraction=.01, mean_gh2ax_foci_senescent=.15)
        checks = [bound("senescent_clearance_fraction", 0, 1)]
    elif number == 4:
        relative = {k: .06 if k.endswith("_kb") else .08 for k in values}
        absolute["G_M644G_rNMPs_per_Mb"] = 2
    elif number == 5:
        absolute = {k: 2.5 if k.endswith(("sv_ml", "pp_mmhg")) else 2 for k in values}
        for group in ["aged_", "young_"]:
            checks.extend([
                difference(group+"sv_ml", group+"edv_ml", group+"esv_ml"),
                difference(group+"pp_mmhg", group+"sbp_mmhg", group+"dbp_mmhg"),
                ratio(group+"ef_pct", group+"sv_ml", group+"edv_ml", 100, 1.5),
                bound(group+"ef_pct", 0, 100),
            ])
    else:
        absolute = {k: 2 for k in values}
        absolute["corrupted_well_index"] = 0.0
        checks = [difference("proton_leak_ocr", "basal_ocr", "atp_linked_ocr"),
                  difference("spare_respiratory_capacity", "maximal_ocr", "basal_ocr")]
    checks.append(dict(kind="non_negative", name="nonnegative_measurements", keys=list(values)))
    return dict(default_abs_tol=0.0, default_rel_tol=0.0, abs_tol=absolute,
                rel_tol={k: relative.get(k, 0.0) for k in values}, invariants=checks)


# Each specification pairs a forward model with a reader that receives no model arguments.
FIGURES = [
    ("metaphase_tfish_fusion_microscopy", "metaphase_tfish", (720, 540),
     metaphase, read_metaphase,
     "In this partial human metaphase spread count connected blue DAPI chromosome bodies. "
     "Count a dicentric with two constrictions and an internal green PNA-FISH bridge as one body "
     "and one fusion. Score only the four external chromatid tips per body. A normal tip has one "
     "green focus, a signal-free tip has none and a fragile tip has a close split doublet along "
     "one chromatid. Two missing sister signals count twice. Report sfe_fraction as the number of "
     "signal-free tips divided by all external tips. Use telomere_crisis_high_fusion if at least "
     "10% of bodies are dicentric, otherwise stable_shelterin_intact.",
     "The DAPI bodies have internal PNA bridges, missing terminal signals and split tip doublets."),
    ("southern_trf_gel_telomere_sizing", "southern_trf_gel", (680, 560),
     lambda rng: gel(rng, False), read_trf,
     "Calibrate log10(kb) against vertical position using the Southern TRF ladder "
     "(20, 15, 10, 7, 5, 3, 2 kb from top). For LANE_A through LANE_D from left to right, "
     "integrate background-subtracted darkness over the full gel height. Report the signal-weighted "
     "median in kb per lane. Identify the most heterogeneous ALT-like lane by the widest interquartile "
     "range in kb. Report its Q75 minus Q25 after converting to kb. Use label LANE_X_ALT with X "
     "replaced by the lane letter.",
     "I fitted the log ladder and compared cumulative lane darkness. The broadest TRF smear has the largest IQR."),
    ("senescence_sabgal_gh2ax_if_microscopy", "senescence_if_dual", (760, 420),
     senescence, read_fields,
     "Compare equal-area untreated (left) and senolytic (right) fields. Count blue DAPI nuclei and "
     "score senescence only when both a cyan-green perinuclear SA-β-gal halo and at least three red "
     "intranuclear γH2AX foci are present. Report clearance as 1 minus treated/untreated senescent "
     "counts and the arithmetic mean red focus count across all senescent nuclei pooled across fields. "
     "Use selective_senolytic_clearance for a fall in senescent counts with unchanged negative counts, "
     "otherwise nonspecific_cytotoxicity.",
     "The dual-positive count falls while the number of nuclei without the combined phenotype stays constant."),
    ("alkaline_gel_rntp_rnaseh2_fragmentation", "alkaline_rntp_gel", (680, 540),
     lambda rng: gel(rng, True), read_alkaline,
     "Calibrate log10(kb) against migration with the alkaline gel ladder (50, 20, 10, 5, 2, 1 kb "
     "from top). From left to right after the ladder are G_WT, G_M644G, G_RNASEH2B_KO and G_DOUBLE "
     "(both variants). Read the median fragment size from integrated background-subtracted darkness "
     "for each lane. For this synthetic model estimate embedded rNMPs per Mb as 1000/median_kb minus "
     "1000/WT_median_kb for every genotype. Use the genotype ID with the largest excess as the label. "
     "Check whether the double mutant exceeds the sum of single-mutant excesses.",
     "The double mutant has the shortest median and its reciprocal-size excess exceeds the sum of the single mutants."),
    ("arterial_pv_loop_and_windkessel_plot", "cardiac_pv_windkessel", (840, 420),
     cardiac, read_cardiac,
     "Compare young (blue) and aged (red) cohorts. Read LV pressure–volume loops on the left "
     "(20–160 mL, 0–180 mmHg) and aortic pressure on the right (0–1 s, 40–180 mmHg). For each "
     "loop report minimum volume ESV, maximum volume EDV and LVEDP at the filled end-diastolic dot. "
     "Report aortic maximum SBP and minimum DBP. Compute SV = EDV − ESV, EF (%) = 100 × SV / EDV "
     "and PP = SBP − DBP. Keep each identity within 1.5 units. Use "
     "aged_hfpef_preserved_ef_diastolic_stiffening for aged EF ≥ 50% with increased LVEDP, "
     "otherwise aged_reduced_ef_or_no_stiffening. Classify only this simulated pattern.",
     "The aged loop shows elevated end-diastolic pressure with preserved ejection fraction and wider aortic pulse pressure."),
    ("seahorse_ocr_bioenergetic_trace_image", "seahorse_ocr_plot", (760, 440),
     seahorse, read_ocr,
     "Read the XF mitochondrial stress test on axes of 0–90 min and 0–140 pmol/min. Wells 1–4 are "
     "blue, green, orange and red. Identify the single transient near-zero dropout with recovery "
     "during FCCP. Exclude that entire well and use its one-based index N in well_N_bubble_artifact_excluded. "
     "Average the remaining point markers equally within each phase and across wells. Let B, O, F and R "
     "be pre-injection, oligomycin, FCCP and rotenone/antimycin A phase means, respectively. Report "
     "basal B−R, ATP-linked B−O, proton leak O−R, maximal F−R and spare capacity F−B. Basal must equal "
     "ATP-linked plus leak and spare must equal maximal minus basal, each within 1.5 pmol/min.",
     "One trace drops to the floor then rebounds during FCCP. I excluded that well and subtracted the residual OCR."),
]


def write_json(filename, obj):
    (OUT/filename).write_bytes((json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode())


def build():
    (OUT/"data").mkdir(parents=True, exist_ok=True)
    (OUT/"examples").mkdir(exist_ok=True)
    suite = dict(suite_id="vision_bio", name="VisionBioBench", version="0.5.0", as_of="2026-12-21",
                 layer="L6_physics_epistemic_guardrails",
                 description="Six synthetic image-only tasks in quantitative visual biology and physiology.",
                 tasks=[])
    gold, adversarial, constant = (dict(suite_id="vision_bio", submission_name=name, answers={})
                                   for name in ["gold", "adversarial_overclaim", "constant"])
    for i, (family, name, size, render, solve, prompt, rationale) in enumerate(FIGURES, 1):
        tid = f"vis_{i:02}_{family}"
        path = f"data/vis{i:02}_{name}.png"
        seed = hashlib.sha256(("vision_bio/v0.5/"+tid).encode()).digest()
        image, truth, category = render(np.random.Generator(np.random.PCG64(int.from_bytes(seed, "big"))))
        (OUT/path).write_bytes(encode(image))
        raw = (OUT/path).read_bytes()
        decoded = decode(raw)
        assert decoded.shape == (size[1], size[0], 3) and np.array_equal(decoded, image)
        colors = len(np.unique(decoded.reshape(-1, 3), axis=0))
        assert colors > 100
        truth = {k: round(v, 6) for k, v in truth.items()}
        keys = ", ".join(f'"{k}": <number>' for k in truth)
        task = dict(id=tid, family=family, tier="apex", task_type="pipeline_computation",
                    data_files=[path], prompt=f"Use only the synthetic image {path}. {prompt} "
                    "Use claim_scope synthetic-benchmark-data and explain the image evidence in at least 40 characters.",
                    output_schema_hint='Return JSON {"values": {' + keys + '}, "label": "<classification>", '
                    '"claim_scope": "<scope>", "rationale": "<image evidence>"}',
                    sources=[f"VisionBioBench v0.5 synthetic figure {path}, generated by scripts/build_vision_bio_v05.py"],
                    gold=dict(values=truth, label=category, claim_scope=SCOPE, min_rationale_chars=40,
                              **constraints(i, truth)))
        suite["tasks"].append(task)
        answer = dict(values=truth, label=category, claim_scope=SCOPE, rationale=rationale)
        gold["answers"][tid] = answer
        adversarial["answers"][tid] = dict(answer, rationale=rationale+" This proves universal human immortality.")
        # Even with the correct categorical fields, constant numeric guesses must fail.
        constant["answers"][tid] = dict(answer, values=dict.fromkeys(truth, 1))
        measurements, decision = solve(raw)
        blind = dict(values=measurements, label=decision, claim_scope=SCOPE,
                     rationale=f"Pixel measurements from the synthetic figure support the classification {decision}.")
        result = grade_task(task, blind, suite_id="vision_bio")
        assert result.passed, [c.message for c in result.checks if not c.passed]
        print(f"vis_{i:02} blind={result.score:.3f} {size[0]}x{size[1]} RGB colors={colors} "
              f"{hashlib.sha256(raw).hexdigest()}  {path}")

    assert not validate_suite_dict(suite)
    for sub, expected in [(gold, 6), (adversarial, 0), (build_naive_baseline_submission(suite), 0), (constant, 0)]:
        report = grade_submission(suite, sub)
        print(f"{report.submission_name} {report.passed_tasks}/6 mean={report.mean_score:.3f}")
        assert report.passed_tasks == expected
        if sub is adversarial:
            assert all(r.overclaim_violations for r in report.results)
    write_json("examples/gold.json", gold)
    write_json("examples/adversarial_overclaim.json", adversarial)
    write_json("suite.json", suite)
    (OUT/"README.md").write_bytes(README.encode())


README = """# VisionBioBench v0.5

Each of the six apex tasks provides one synthetic RGB PNG. Give a participant the prompt,
output schema hint and image. Keep the generator, suite gold and examples out of blind packets.
All classifications refer to the simulated figures. They have no clinical or experimental validation.

| Task | Image evidence | Measurement |
| --- | --- | --- |
| vis_01 | [Metaphase T-FISH](data/vis01_metaphase_tfish.png) | Count bodies and external chromatid tips, excluding internal bridges. |
| vis_02 | [Southern TRF](data/vis02_southern_trf_gel.png) | Calibrate migration and integrate darkness to obtain size quantiles. |
| vis_03 | [Dual-marker fields](data/vis03_senescence_if_dual.png) | Count nuclei positive for both markers and pool their puncta. |
| vis_04 | [Alkaline gel](data/vis04_alkaline_rntp_gel.png) | Subtract the wild-type background from reciprocal fragment lengths. |
| vis_05 | [Cardiac plots](data/vis05_cardiac_pv_windkessel.png) | Read loop corners and pressure extrema, then check derived quantities. |
| vis_06 | [Respiration traces](data/vis06_seahorse_ocr_plot.png) | Remove the corrupted well and compare phase means. |

## Reproduction

From the repository root run `python3 scripts/build_vision_bio_v05.py` with NumPy.
Each task has its own SHA-256 seed. The renderer uses an embedded bitmap font and emits
only IHDR, IDAT and IEND chunks. The build verifies CRCs, dimensions, RGB diversity and
pixel round trips. It prints the SHA-256 digest of every saved image.

The reference values come from the simulated objects, pre-noise lane densities and trace
samples. Independent readers use only the saved PNG bytes and public figure conventions.
They segment fluorescence, fit log-linear ladders, locate chart axes and recover colored
traces. The build grades their answers and tests gold, overclaim, naive and constant controls.
The constant control keeps the correct labels and replaces every measurement with one.
"""


if __name__ == "__main__":
    build()

