"""Build and blind-check four synthetic PolFidelityBench biophysics tasks.

Run with Python 3.11+. The forward pass uses the lab, while solve_* functions
take TSV records alone, fitting independent implementations of the public laws.
No installed science packages, network, or repository history are required.
"""
import csv
import hashlib
import json
import math
import operator
import random
import sys
from itertools import product
from pathlib import Path
from statistics import fmean, linear_regression
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from biotwinbench.grader import grade_submission, grade_task
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict
from biotwinbench.simulators import polymerase_engine as lab

BASE = ROOT / "benchmarks/polfidelitybench"
SLUGS = {
    15: "tautomeric_wc_misincorporation_biophysics",
    16: "rntp_steric_gate_rnaseh2_top1_id4_scars",
    17: "streisinger_homopolymer_slippage_mutsa_mutsb",
    18: "pola_okazaki_nucleosome_dyad_scars",
}
IDS = {n: f"pol_x{n}_{slug}" for n, slug in SLUGS.items()}
SCOPE = "synthetic-benchmark-data"


def stream(n, purpose):
    key = f"PolFidelityBench/v0.5/{IDS[n]}/{purpose}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def write_panel(out, n, rows, channels, sd):
    noise = stream(n, "measurement")
    stream(n, "order").shuffle(rows)
    with (out / (IDS[n] + ".tsv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            for key in channels:
                row[key] = format(row[key] * math.exp(noise.gauss(0, sd)), ".10g")
            writer.writerow(row)


def read_panel(out, n):
    with (out / (IDS[n] + ".tsv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def identity(total, *parts):
    return dict(kind="linear_identity", name=total + "_balance", tol=1e-9,
                terms=[[k, 1] for k in parts] + [[total, -1]], target=0.)


def task(n, prompt, values, label, reason, fractions, balances, *, exact=(), signed=()):
    path = "data/" + IDS[n] + ".tsv"
    constraints = [dict(kind="non_negative", keys=[k for k in values if k not in signed], tol=0.)]
    constraints.extend(dict(kind="bounded_range", key=k, min=0., max=1.) for k in fractions)
    constraints.extend(balances)
    hint = dict(values=dict.fromkeys(values, "<float>"), label="<code from prompt>",
                claim_scope="<scope>", rationale="<method and limitations, at least 60 characters>")
    tolerance = dict.fromkeys(exact, 0.)
    gold = dict(values=values, label=label, claim_scope=SCOPE, invariants=constraints,
                default_abs_tol=0., default_rel_tol=.035, abs_tol=tolerance, rel_tol=tolerance,
                min_rationale_chars=60, forbid=[r"clinically[\s-]+proven", r"human[\s-]+clinical"])
    spec = dict(id=IDS[n], family=SLUGS[n], tier="apex", task_type="pipeline_computation",
                data_files=[path], sources=[f"BioTwinBench v0.5 synthetic assay panel, {path}."],
                prompt=f"Use only {path}. " + prompt + " Estimate noise-free values within 3.5% relative "
                "error. Integer targets must be exact. Preserve all balances to absolute error 1e-9. "
                "Use claim_scope synthetic-benchmark-data and explain the inference and its limits "
                "in at least 60 characters. Avoid clinical claims.",
                output_schema_hint="Return JSON matching " + json.dumps(hint).replace('"<float>"', '<float>'),
                gold=gold)
    answer = dict(values=values, label=label, claim_scope=SCOPE, rationale=reason)
    bad = dict(answer, values=dict(values, **{fractions[0]: 1.1}),
               rationale="This is clinically proven and establishes human clinical efficacy in patients.")
    return spec, answer, bad


def tautomer_panel(out):
    draw = stream(15, "latent").uniform
    p = dict(dg_gt=draw(6.1, 6.6), dg_ac=draw(6.7, 7.2), steric_shift=draw(-1.1, -.6),
             ph_slope=draw(.65, .95), wobble_rate=draw(.0016, .0026), mn_factor=draw(1.8, 2.6),
             escape_wc=draw(.32, .55), escape_wobble=draw(.012, .024))
    rows = []
    for pair, arm, ph, temp, ion in product(("GT", "AC"), ("WT", "steric", "D275A"),
                                           (6.8, 7.1, 7.4, 7.8, 8.2), (298, 305, 310, 315), ("Mg", "Mn")):
        if arm == "D275A" and ion == "Mn":
            continue
        r = lab.simulate_tautomeric_misincorporation(ph, temp, ion, arm, pair, **p)
        rows.append(dict(pair=pair, arm=arm, pH=ph, T_K=temp, ion=ion,
                         insertion_s=r["insertion_s"], escaped_s=r["escaped_s"]))
    write_panel(out, 15, rows, ["insertion_s", "escaped_s"], .018)
    ref = lab.simulate_tautomeric_misincorporation(**p)
    hold = lab.simulate_tautomeric_misincorporation(8.1, 312, "Mn", "D275A", **p)
    v = dict(dg_gt=p["dg_gt"], dg_ac=p["dg_ac"], steric_shift=p["steric_shift"],
             ph_slope=p["ph_slope"], mn_factor=p["mn_factor"], escape_wc=p["escape_wc"],
             escape_wobble=p["escape_wobble"], escape_ratio=p["escape_wc"] / p["escape_wobble"],
             wt_wc_s=ref["escaped_wc_s"], wt_wobble_s=ref["escaped_wobble_s"],
             wt_total_s=ref["escaped_s"], held_escaped_s=hold["escaped_s"])
    label = "tautomeric_escape" if v["wt_wc_s"] > v["wt_wobble_s"] else "wobble_proofreading"
    return task(15, (
        "Fit both stopped-flow rates (s^-1, independent log noise SD 0.018) to a latent mixture. "
        "GT denotes G*·T versus wobble G·T and AC denotes A·C* versus wobble A·C. In kcal/mol, "
        "G = dg_pair - 0.012(T-310) - sign*ph_slope*(pH-7.4) + steric_shift*I(steric), "
        "with sign +1 for GT and -1 for AC. The water-exclusion shift is signed. "
        "Use f=1/(1+exp(G/(RT))), R=0.001987204, u=(1/310-1/T)/R. "
        "Transition-state rates are W=85*f*exp(5u)*m and B=b*(1-f)*exp(8u)*m^2, with unknown b "
        "and m=1 for Mg or mn_factor for Mn. Insertion is W+B. Surviving flux is W*escape_wc "
        "+ B*escape_wobble with shared probabilities except both are 1 for exo-dead POLE D275A. "
        "Report reference energies, shift, slope, Mn multiplier, intact escape probabilities and WC/wobble "
        "escape ratio (match your probability quotient to 1e-9). Partition WT escaped GT at "
        "pH 7.4, 310 K, Mg into WC + wobble = total. "
        "Use label tautomeric_escape if WC contributes more there, else wobble_proofreading. "
        "Predict escaped GT for D275A at pH 8.1, 312 K, Mn."
    ), v, label, "Jointly fitting insertion and surviving flux separates the two geometries via pH reversal "
       "and exonuclease loss. The fitted rates apply only to this synthetic mixture.",
       ["escape_wc", "escape_wobble"], [identity("wt_total_s", "wt_wc_s", "wt_wobble_s"),
       dict(kind="ratio_identity", name="escape_ratio", num_key="escape_wc", den_key="escape_wobble",
            result_key="escape_ratio", tol=1e-9)],
       signed=["steric_shift"])


def ribose_panel(out):
    draw = stream(16, "latent").uniform
    p = dict(gate=draw(76000, 95000), m644g_fold=draw(3.8, 4.6), l612m_fold=draw(2., 2.8),
             rer_capacity=draw(3200, 4200), top1_capacity=draw(1250, 1650), sting_half=draw(2400, 3200))
    hypo, kd = draw(.12, .25), draw(.06, .14)
    rows = []
    for arm, pool, repeat in product(("WT", "M644G", "L612M", "RNASEH2B_hypo", "TOP1_KD", "RNR_low"),
                                     (110, 135, 160, 195, 240, 310, 400), range(2, 6)):
        r = lab.simulate_rntp_rnaseh2_excision_scars(
            pool, arm if arm in ("M644G", "L612M") else "WT",
            hypo if arm == "RNASEH2B_hypo" else 1, kd if arm == "TOP1_KD" else 1,
            rnr_flux=.5 if arm == "RNR_low" else 1, repeat_bp=repeat, **p)
        rows.append(dict(arm=arm, pool=pool, repeat_bp=repeat, genomic=r["rNMP_persistent"],
                         ID4=r["ID4"], ISG15=r["ISG15"], viability=r["viability"]))
    write_panel(out, 16, rows, ["genomic", "ID4", "ISG15", "viability"], .012)
    rescue = lab.simulate_rntp_rnaseh2_excision_scars(180, "M644G", hypo, kd, **p)
    double = lab.simulate_rntp_rnaseh2_excision_scars(180, "M644G", hypo, **p)
    v = dict(**p, hypo=hypo, kd=kd, **rescue, double_ID4=double["ID4"],
             double_viability=double["viability"])
    label = ("scar_only_rescue" if v["ID4"] < .25 * v["double_ID4"] and v["cGAS_STING"] > .9
             else "other_response")
    return task(16, (
        "Fit the synthetic Pol epsilon M644G and Pol delta L612M steric gates and RNASEH2B "
        "hypomorph response in a synthetic Aicardi-Goutieres model. The four assay columns have "
        "independent log noise SD 0.012. Use expected "
        "events/Mb. Effective rNTP/dNTP ratio q equals pool, doubled for RNR_low. Incorporated "
        "I=1e6*q/(q+gate/f), where f is the corresponding mutant fold or 1. RER repairs "
        "R=h*I*rer_capacity/(I+rer_capacity), with h=hypo for RNASEH2B_hypo and 1 otherwise. "
        "TOP1 cleaves C=k*(I-R)*top1_capacity/(I-R+top1_capacity), k=kd for TOP1_KD else 1. "
        "Persistent genomic P=I-R-C. Repeat-specific ID4=C*0.008*(6-repeat_bp). The cytosolic "
        "cGAS_STING signal S=P^5/(P^5+sting_half^5), ISG15=1+24S, viability=exp(-P/12000-C/4000). "
        "Report gate, both folds, both capacities, sting_half and residual activities. At pool 180 and "
        "repeat length 3 predict M644G + RNASEH2B_hypo + TOP1_KD with I=R+C+P, ID4, S, ISG15 and "
        "viability. Compare with double_ID4 and double_viability omitting TOP1_KD. Use label "
        "scar_only_rescue if triple ID4 is below 25% of double ID4 and triple S>0.9, else other_response."
    ), v, label, "Pool titration and repeat-specific cleavage identify separate saturating pathways. "
       "Persistent burden can increase despite fewer deletions in this synthetic cell model.",
       ["hypo", "kd", "cGAS_STING", "viability", "double_viability"],
       [identity("rNMP_incorporated", "rNMP_repaired_RER", "rNMP_top1_cleaved", "rNMP_persistent")])


def slippage_panel(out):
    draw = stream(17, "latent").uniform
    p = dict(initiation=draw(2.5, 4.), slope=draw(.41, .52), edit_max=draw(.91, .97),
             cutoff=draw(2.75, 3.2), alpha_capacity=draw(85, 130), beta_capacity=draw(40, 70),
             insertion_fraction=draw(.3, .48))
    rows = []
    for arm, length, motif in product(("WT", "POLE_exo", "MSH6_KO", "MSH3_KO"), range(4, 17), (1, 2, 4)):
        if length % motif or length < 2 * motif or (length, motif) in ((14, 1), (12, 4)):
            continue
        r = lab.simulate_homopolymer_strand_slippage(length, motif, pole_exo=arm == "POLE_exo",
                                                     msh6=arm != "MSH6_KO", msh3=arm != "MSH3_KO", **p)
        rows.append(dict(arm=arm, length_bp=length, motif_bp=motif, ID1=r["ID1"], ID2=r["ID2"],
                         dinucleotide=r["indels"] if motif == 2 else 0., EMAST=r["EMAST"]))
    write_panel(out, 17, rows, ["ID1", "ID2", "dinucleotide", "EMAST"], .016)
    ref = lab.simulate_homopolymer_strand_slippage(12, 2, **p)
    v = dict(**p, dimer_slipped=ref["slipped"], dimer_edited=ref["proofread"],
             dimer_alpha=ref["MutSa"], dimer_beta=ref["MutSb"], dimer_indels=ref["indels"])
    for ko in (6, 3):
        for length, motif, channel in ((14, 1, "mono"), (12, 4, "tetra")):
            r = lab.simulate_homopolymer_strand_slippage(length, motif, pole_exo=True,
                                                         msh6=ko != 6, msh3=ko != 3, **p)
            v[f"exo_msh{ko}_{channel}"] = r["indels"]
            if motif == 1:
                v[f"exo_msh{ko}_ID1"] = r["ID1"]
                v[f"exo_msh{ko}_ID2"] = r["ID2"]
    v["msi_onset_bp"] = next(length for length in range(4, 19) if
                              lab.simulate_homopolymer_strand_slippage(length, 1, **p)["indels"] >= 1.)
    label = ("dissociated" if v["exo_msh6_mono"] > v["exo_msh3_mono"] and
             v["exo_msh6_tetra"] < v["exo_msh3_tetra"] else "concordant")
    balances = [identity("dimer_slipped", "dimer_edited", "dimer_alpha", "dimer_beta", "dimer_indels")]
    for ko in (6, 3):
        balances.append(identity(f"exo_msh{ko}_mono", f"exo_msh{ko}_ID1", f"exo_msh{ko}_ID2"))
    return task(17, (
        "Infer a Streisinger model from duplex indels per million tracts with independent log noise "
        "SD 0.016 on nonzero channels. One motif slips. At length L and motif m in bp, S=initiation*"
        "exp(slope*(L-4))/m. Proofread E=S*edit_max/(1+exp(3*(m-cutoff))) with continuous cutoff "
        "in bp, or E=0 in POLE_exo. Let U=S-E. For m=1,2,4 multiply alpha_capacity by (1,0.6,0) "
        "and beta_capacity by (0,0.5,1) respectively to get A,B. MSH6_KO zeros A and MSH3_KO zeros B. "
        "MutS alpha repair, MutS beta repair and surviving indels are proportional to A:B:U and sum to U. "
        "A shared insertion_fraction splits monomer indels into ID1 insertions and ID2 deletions. "
        "Tetranucleotide indels are EMAST. Report all seven parameters, the WT L=12 dimer partition "
        "(slipped=edited+alpha+beta+indels), "
        "and first integer WT monomer length 4..18 with at least one expected indel per million. "
        "For POLE_exo combined separately with each KO predict total indels at L=14 mono and L=12 tetra, "
        "including the monomer partition ID1+ID2=mono. "
        "Use label dissociated if MSH6 loss gives more mono and fewer tetra indels than MSH3 loss "
        "in that background, else concordant."
    ), v, label, "The exonuclease contrast identifies editing before repair. Single knockouts isolate "
       "the two capacity terms, allowing conditional synthetic predictions for double mutants.",
       ["edit_max", "insertion_fraction"], balances, exact=["msi_onset_bp"])


def chromatin_panel(out):
    rng = stream(18, "latent")
    p = dict(spacing_bp=rng.randint(161, 169), entry_bp=rng.randint(61, 72),
             barrier=rng.uniform(.78, .91), displacement=rng.uniform(3.2, 4.5))
    shift, caf = rng.randint(18, 31), rng.uniform(.31, .52)
    fen, slow = rng.uniform(.23, .42), rng.uniform(.55, .72)
    arms = dict(WT={}, FEN1_hypo=dict(fen1=fen), CAF1_KD=dict(caf1=caf, shift_bp=shift),
                POLD1_slow=dict(processivity=slow))
    rows = []
    for arm, x, j in product(arms, range(-200, 201), (0, 6, 12, 18, 24)):
        r = lab.simulate_pola_nucleosome_scars(x, j, **arms[arm], **p)
        rows.append(dict(arm=arm, dyad_bp=x, junction_bp=j, density=r["mutation_density"]))
    write_panel(out, 18, rows, ["density"], .012)
    combined = dict(caf1=caf, shift_bp=shift, fen1=fen)
    positions = list(product(range(-200, 201), range(26)))

    def profile(arm):
        return [lab.simulate_pola_nucleosome_scars(x, j, **arm, **p) for x, j in positions]

    cf = profile(combined)
    retained = fmean(r["retained_fraction"] for r in cf)
    fen_removed = fmean(r["fen1_removed"] for r in cf)
    ref = fmean(r["retained_fraction"] for r in profile({}))
    old = lab.simulate_pola_nucleosome_scars(-p["entry_bp"], 0, **combined, **p)
    peak = lab.simulate_pola_nucleosome_scars(shift - p["entry_bp"], 0, **combined, **p)
    wt = lab.simulate_pola_nucleosome_scars(-p["entry_bp"], 0, **p)
    v = dict(**p, shift_bp=shift, fen1=fen, caf1=caf, processivity=slow, wt_mean=ref,
             retained=retained, removed=1 - retained, fen1_removed=fen_removed,
             dna2_removed=fmean(r["dna2_removed"] for r in cf), wt_entry=wt["mutation_density"],
             old_entry=old["mutation_density"], shifted_entry=peak["mutation_density"])
    label = "local_rescue_global_excess" if v["old_entry"] < v["wt_entry"] and retained > ref else "other_pattern"
    return task(18, (
        "Recover periodic lagging-strand Pol alpha scars around nucleosome dyads. For signed position x, "
        "let d be the shortest distance from x to any entry at -entry_bp+shift+k*spacing_bp, k integer. "
        "Fit integer spacing 145..185 and entry_bp 50..80. Only CAF1_KD shifts entries by an unknown "
        "integer shift_bp in 10..40 and multiplies occupancy by caf1. Stall probability is "
        "barrier*occupancy*exp(-0.5*(d/11)^2). Displacement reach is displacement*processivity*"
        "(1-stall)*(1-(j+0.5)/26) at distance j from the Okazaki junction in the 26 nt patch. "
        "Only POLD1_slow alters processivity and only FEN1_hypo alters fen1. Activities and occupancy "
        "default to 1. Retained fraction r=exp(-reach*(0.8*fen1+0.2)), with removal split between "
        "FEN1 and DNA2 as 0.8*fen1 to 0.2. Measured density per million sites is (2+80r) times "
        "independent lognormal noise (log mean 0, SD 0.012). Fit spacing by periodic analysis, phase, "
        "shift and all five continuous parameters. Predict CAF1_KD + FEN1_hypo. Average uniformly over "
        "every integer x=-200..200 and j=0..25 for wt_mean retention and combined retained + removed = 1, "
        "removed = fen1_removed + dna2_removed. At j=0 report densities for WT and combined at x=-entry_bp "
        "(wt_entry and old_entry), and combined at x=-entry_bp+shift_bp (shifted_entry). Use label "
        "local_rescue_global_excess if old_entry < wt_entry and retained > wt_mean, else other_pattern."
    ), v, label, "Periodic alignment distinguishes entry shifts from lower occupancy. Integrating all patch "
       "positions separates local rescue from global retention in this synthetic chromatin model.",
       ["barrier", "fen1", "caf1", "processivity", "wt_mean", "retained", "removed", "fen1_removed", "dna2_removed"],
       [dict(kind="linear_identity", name="patch_balance", terms=[["retained", 1], ["removed", 1]],
             target=1., tol=1e-9), identity("removed", "fen1_removed", "dna2_removed")],
       exact=["spacing_bp", "entry_bp", "shift_bp"])


# Inverse pass. Only public model constants and observed channels enter the fits.
def least_squares(columns, response, damping=0.):
    """Solve small damped normal equations with partial pivoting."""
    n = len(columns)
    a = [[sum(map(operator.mul, x, y)) for y in [*columns, response]] for x in columns]
    for i in range(n):
        a[i][i] *= 1 + damping
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(a[j][i]))
        a[i], a[pivot] = a[pivot], a[i]
        scale = a[i][i]
        a[i] = [x / scale for x in a[i]]
        for j in range(n):
            if i != j:
                a[j] = [x - a[j][i] * y for x, y in zip(a[j], a[i])]
    return [row[-1] for row in a]


def fit(residuals, initial):
    """Levenberg-Marquardt with finite differences and relative column scaling."""
    p, damping = initial, .01
    r = residuals(p)
    for _ in range(60):
        columns = []
        for i, value in enumerate(p):
            h = 1e-5 * max(abs(value), .001)
            other = residuals(p[:i] + [value + h] + p[i+1:])
            columns.append([(a - b) / h for a, b in zip(other, r)])
        step = least_squares(columns, r, damping)
        proposed = [a - b for a, b in zip(p, step)]
        try:
            new = residuals(proposed)
        except (OverflowError, ValueError, ZeroDivisionError):
            damping *= 10
            continue
        loss = sum(x*x for x in r)
        improvement = loss - sum(x*x for x in new)
        if improvement > 0:
            p, r = proposed, new
            damping /= 3
            if improvement < 1e-12:
                break
        else:
            damping *= 10
            if damping > 1e8:
                break
    return p


def solve_tautomer(rows):
    data = [(r["pair"], r["arm"], float(r["pH"]), float(r["T_K"]), r["ion"],
             float(r["insertion_s"]), float(r["escaped_s"])) for r in rows]

    def rates(p, pair, arm, ph, t, ion):
        gt, ac, shift, slope, b, mn, wc, wobble = p
        g = gt - slope * (ph - 7.4) if pair == "GT" else ac + slope * (ph - 7.4)
        g += -.012 * (t - 310) + shift * (arm == "steric")
        f = 1 / (1 + math.exp(g / (.001987204 * t)))
        u = (1/310 - 1/t) / .001987204
        m = mn if ion == "Mn" else 1
        w, z = 85 * f * math.exp(5*u) * m, b * (1-f) * math.exp(8*u) * m*m
        if arm == "D275A":
            wc = wobble = 1
        return w + z, w * wc, z * wobble

    def errors(p):
        result = []
        for pair, arm, ph, t, ion, ins, esc in data:
            total, w, z = rates(p, pair, arm, ph, t, ion)
            result.extend((math.log(total / ins), math.log((w + z) / esc)))
        return result

    p = fit(errors, [6., 7., -.5, 1., .003, 2., .5, .03])
    gt, ac, shift, slope, _, mn, wc, wobble = p
    _, w, z = rates(p, "GT", "WT", 7.4, 310, "Mg")
    hold, _, _ = rates(p, "GT", "D275A", 8.1, 312, "Mn")
    return dict(dg_gt=gt, dg_ac=ac, steric_shift=shift, ph_slope=slope, mn_factor=mn,
                escape_wc=wc, escape_wobble=wobble, escape_ratio=wc/wobble,
                wt_wc_s=w, wt_wobble_s=z, wt_total_s=w+z, held_escaped_s=hold), (
                    "tautomeric_escape" if w > z else "wobble_proofreading")


def solve_ribose(rows):
    data = [(r["arm"], float(r["pool"]), int(r["repeat_bp"]),
             [float(r[k]) for k in ("genomic", "ID4", "ISG15", "viability")]) for r in rows]

    def predict(p, arm, pool, repeat):
        gate, m, l, rer, top, half, h, k = p
        q = pool * (2 if "RNR_low" in arm else 1)
        factor = m if "M644G" in arm else l if "L612M" in arm else 1.
        inc = 1e6 / (1 + gate / (q * factor))
        repaired = (h if "RNASEH2B_hypo" in arm else 1.) / (1/inc + 1/rer)
        cleaved = (k if "TOP1_KD" in arm else 1.) / (1/(inc - repaired) + 1/top)
        remaining = inc - repaired - cleaved
        s = 1 / (1 + (half/remaining)**5)
        return (remaining, cleaved * .008 * (6-repeat), 1 + 24*s,
                math.exp(-remaining/12000 - cleaved/4000), inc, repaired, cleaved, s)

    def errors(p):
        return [math.log(model / actual) for arm, pool, repeat, observed in data
                for model, actual in zip(predict(p, arm, pool, repeat), observed)]

    p = fit(errors, [1e5, 3., 2., 3000., 1000., 3000., .3, .2])
    gate, m, l, rer, top, half, h, k = p
    double = predict(p, "M644G+RNASEH2B_hypo", 180, 3)
    rem, id4, isg, viable, inc, rep, cut, s = predict(p, "M644G+RNASEH2B_hypo+TOP1_KD", 180, 3)
    return dict(gate=gate, m644g_fold=m, l612m_fold=l, rer_capacity=rer, top1_capacity=top,
                sting_half=half, hypo=h, kd=k, rNMP_incorporated=inc, rNMP_repaired_RER=rep,
                rNMP_top1_cleaved=cut, rNMP_persistent=rem, ID4=id4, cGAS_STING=s, ISG15=isg,
                viability=viable, double_ID4=double[1], double_viability=double[3]), (
                    "scar_only_rescue" if id4 < .25 * double[1] and s > .9 else "other_response")


def solve_slippage(rows):
    data = [(r["arm"], int(r["length_bp"]), int(r["motif_bp"]),
             sum(float(r[key]) for key in ("ID1", "ID2", "dinucleotide", "EMAST"))) for r in rows]

    def spectrum(p, arm, length, motif):
        start, slope, efficiency, cutoff, a, b = p
        s = start / motif * math.exp(slope * (length - 4))
        e = 0 if "POLE_exo" in arm else s * efficiency / (1 + math.exp(3 * (motif-cutoff)))
        u = s - e
        a *= {1: 1, 2: .6, 4: 0}[motif] if "MSH6_KO" not in arm else 0
        b *= {1: 0, 2: .5, 4: 1}[motif] if "MSH3_KO" not in arm else 0
        return s, e, a*u/(a+b+u), b*u/(a+b+u), u*u/(a+b+u)

    def errors(p):
        return [math.log(spectrum(p, arm, length, motif)[-1] / observed)
                for arm, length, motif, observed in data]

    p = fit(errors, [2., .4, .9, 2.5, 100., 100.])
    s, e, a, b, indels = spectrum(p, "WT", 12, 2)
    onset = next(i for i in range(4, 19) if spectrum(p, "WT", i, 1)[-1] >= 1)
    v = dict(initiation=p[0], slope=p[1], edit_max=p[2], cutoff=p[3], alpha_capacity=p[4],
             beta_capacity=p[5], dimer_slipped=s, dimer_edited=e, dimer_alpha=a, dimer_beta=b,
             dimer_indels=indels, msi_onset_bp=onset)
    log_odds = fmean(math.log(float(r["ID1"]) / float(r["ID2"])) for r in rows if r["motif_bp"] == "1")
    v["insertion_fraction"] = 1 / (1 + math.exp(-log_odds))
    for ko in (6, 3):
        arm = f"POLE_exo+MSH{ko}_KO"
        v[f"exo_msh{ko}_mono"] = spectrum(p, arm, 14, 1)[-1]
        v[f"exo_msh{ko}_tetra"] = spectrum(p, arm, 12, 4)[-1]
        v[f"exo_msh{ko}_ID1"] = v[f"exo_msh{ko}_mono"] * v["insertion_fraction"]
        v[f"exo_msh{ko}_ID2"] = v[f"exo_msh{ko}_mono"] - v[f"exo_msh{ko}_ID1"]
    return v, ("dissociated" if v["exo_msh6_mono"] > v["exo_msh3_mono"] and
               v["exo_msh6_tetra"] < v["exo_msh3_tetra"] else "concordant")


def solve_chromatin(rows):
    # Project log retention against remaining patch length through the origin.
    # Downweight late junctions, where the log transform amplifies noise.
    grouped = {}
    for r in rows:
        key = (r["arm"], int(r["dyad_bp"]))
        u = 1 - (int(r["junction_bp"]) + .5) / 26
        y = -math.log((float(r["density"]) - 2) / 80)
        grouped.setdefault(key, []).append((u, y))
    xs = range(-200, 201)

    def profile(arm):
        return [sum(u*y for u, y in grouped[arm, x]) / sum(u*u for u, _ in grouped[arm, x]) for x in xs]

    wt = profile("WT")

    def wave(x, period, phase):
        return math.exp(-.5 * (math.remainder(x + phase, period) / 11)**2)

    # Fourier scan with intercept and four harmonics to resolve narrow peaks.
    def power_loss(period):
        waves = [[1.] * len(xs)]
        for k in range(1, 5):
            for func in (math.cos, math.sin):
                waves.append([func(math.tau*k*x/period) for x in xs])
        coef = least_squares(waves, wt)
        return sum((y - sum(a*b for a, b in zip(coef, row)))**2 for y, row in zip(wt, zip(*waves)))

    period = min(range(145, 186), key=power_loss)

    def fit_phase(y, phase):
        shape = [wave(x, period, phase) for x in xs]
        slope, intercept = linear_regression(shape, y)
        loss = sum((v - intercept - slope*w)**2 for w, v in zip(shape, y))
        return loss, intercept, -slope / intercept

    entry = min(range(50, 81), key=lambda e: fit_phase(wt, e)[0])
    _, displacement, barrier = fit_phase(wt, entry)
    caf_profile = profile("CAF1_KD")
    shift = min(range(10, 41), key=lambda s: fit_phase(caf_profile, entry-s)[0])
    caf = fit_phase(caf_profile, entry-shift)[2] / barrier
    cleavage = fit_phase(profile("FEN1_hypo"), entry)[1] / displacement
    slow = fit_phase(profile("POLD1_slow"), entry)[1] / displacement

    def retained(x, j, combined=True):
        phase = entry - shift if combined else entry
        stall = barrier * wave(x, period, phase) * (caf if combined else 1)
        scale = displacement * (cleavage if combined else 1)
        return math.exp(-scale * (1-stall) * (25.5-j) / 26)

    avg = fmean(retained(x, j) for x in xs for j in range(26))
    ref = fmean(retained(x, j, False) for x in xs for j in range(26))
    dna = (1 - avg) * .2 / cleavage
    old = 2 + 80 * retained(-entry, 0)
    wt_entry = 2 + 80 * retained(-entry, 0, False)
    return dict(spacing_bp=period, entry_bp=entry, shift_bp=shift, displacement=displacement,
                barrier=barrier, fen1=(cleavage-.2)/.8, caf1=caf, processivity=slow, wt_mean=ref,
                retained=avg, removed=1-avg, fen1_removed=1-avg-dna, dna2_removed=dna,
                wt_entry=wt_entry, old_entry=old, shifted_entry=2 + 80 * retained(shift-entry, 0)), (
                    "local_rescue_global_excess" if old < wt_entry and avg > ref else "other_pattern")


SOLVERS = {15: solve_tautomer, 16: solve_ribose, 17: solve_slippage, 18: solve_chromatin}


def blind_answers(out):
    answers = {}
    for n, solver in SOLVERS.items():
        values, label = solver(read_panel(out, n))
        answers[IDS[n]] = dict(values=values, label=label, claim_scope=SCOPE,
                               rationale="Fit the specified synthetic response laws to the training panel "
                                         "and evaluate the held-out conditions within that model only.")
    return answers


def linear_forecasts(n, rows, fitted):
    """Give additive OLS the blind fit for every field except observed-channel forecasts."""
    def predict(data, features, response, query):
        design = [[1, *features(r)] for r in data]
        coef = least_squares(list(zip(*design)), [response(r) for r in data])
        return sum(c*x for c, x in zip(coef, [1, *query]))

    if n == 15:
        gt = [r for r in rows if r["pair"] == "GT"]
        return dict(held_escaped_s=predict(gt, lambda r: [float(r["pH"]), float(r["T_K"]),
                                                        r["ion"] == "Mn", r["arm"] == "D275A",
                                                        r["arm"] == "steric"],
                                           lambda r: float(r["escaped_s"]), [8.1, 312, 1, 1, 0]))
    if n == 16:
        arms = ["M644G", "RNASEH2B_hypo", "TOP1_KD", "RNR_low", "L612M"]
        return {key: predict(rows, lambda r: [float(r["pool"]), int(r["repeat_bp"]),
                                               *(r["arm"] == a for a in arms)],
                             lambda r: float(r[key]), [180, 3, 1, 1, 1, 0, 0])
                for key in ("ID4", "ISG15", "viability")}
    if n == 17:
        result = {}
        for m, length, name in ((1, 14, "mono"), (4, 12, "tetra")):
            panel = [r for r in rows if int(r["motif_bp"]) == m]
            for ko in (6, 3):
                result[f"exo_msh{ko}_{name}"] = predict(
                    panel, lambda r: [int(r["length_bp"]), r["arm"] == "POLE_exo",
                                      r["arm"] == "MSH6_KO", r["arm"] == "MSH3_KO"],
                    lambda r: sum(float(r[k]) for k in ("ID1", "ID2", "EMAST")),
                    [length, 1, ko == 6, ko == 3])
        return result
    # Allow arbitrary position effects by fitting additive arm contrasts at each entry.
    result = {}
    for key, shift in (("old_entry", 0), ("shifted_entry", fitted["shift_bp"])):
        panel = [r for r in rows if int(r["dyad_bp"]) == shift - fitted["entry_bp"]
                 and int(r["junction_bp"]) == 0 and r["arm"] != "POLD1_slow"]
        result[key] = predict(panel, lambda r: [r["arm"] == "FEN1_hypo", r["arm"] == "CAF1_KD"],
                              lambda r: float(r["density"]), [1, 1])
    return result


def verify_panels(out):
    # Whitelist assay columns. Prevent accidentally publishing latent fits or held-out arms.
    schemas = {
        15: "pair arm pH T_K ion insertion_s escaped_s",
        16: "arm pool repeat_bp genomic ID4 ISG15 viability",
        17: "arm length_bp motif_bp ID1 ID2 dinucleotide EMAST",
        18: "arm dyad_bp junction_bp density",
    }
    for n, columns in schemas.items():
        rows = read_panel(out, n)
        assert list(rows[0]) == columns.split()
        assert all(None not in r and "+" not in r["arm"] for r in rows)
        if n == 15:
            assert not any(r["arm"] == "D275A" and r["ion"] == "Mn" for r in rows)
        if n == 16:
            assert {r["arm"] for r in rows} == {"WT", "M644G", "L612M", "RNASEH2B_hypo", "TOP1_KD", "RNR_low"}
        if n == 17:
            assert not any((r["length_bp"], r["motif_bp"]) in {("14", "1"), ("12", "4")} for r in rows)
        if n == 18:
            assert {r["arm"] for r in rows} == {"WT", "FEN1_hypo", "CAF1_KD", "POLD1_slow"}
            assert {int(r["dyad_bp"]) for r in rows} == set(range(-200, 201))


def verify(out, suite, gold, bad):
    verify_panels(out)
    assert not validate_suite_dict(suite)
    full = grade_submission(suite, gold)
    assert full.total_tasks == full.passed_tasks == 35 and full.mean_score == 1
    assert grade_submission(suite, bad).passed_tasks == 0
    apex = dict(suite, tasks=suite["tasks"][-4:])
    blind = blind_answers(out)
    result = grade_submission(apex, dict(answers=blind))
    assert result.passed_tasks == 4, [c.message for r in result.results for c in r.checks if not c.passed]
    print("Blind inverse solvers 4/4")
    linear, constant = {}, {}
    for n, spec in zip(IDS, apex["tasks"], strict=True):
        tid = IDS[n]
        assert spec["id"] == tid
        ans = blind[tid]
        vals = ans["values"]
        assert vals.keys() == spec["gold"]["values"].keys()
        errors = [abs(vals[k] / target - 1) for k, target in spec["gold"]["values"].items()]
        print(f"pol_x{n} blind maximum relative error {max(errors):.3%}")
        forecasts = linear_forecasts(n, read_panel(out, n), vals)
        linear[tid] = dict(ans, values={**vals, **forecasts})
        constant[tid] = dict(ans, values=dict.fromkeys(vals, .5))
        # Probe balances inside the numeric tolerances and overclaims in isolation.
        for inv in spec["gold"]["invariants"]:
            if inv["kind"] == "linear_identity":
                key = inv["terms"][0][0]
                probe = dict(ans, values={**vals, key: vals[key] + 1e-7})
                assert grade_task(spec, probe).conservation_violations
        for phrase in ("clinically proven", "human clinical"):
            probe = dict(ans, rationale=f"This is {phrase} evidence of efficacy for every individual in the population.")
            assert grade_task(spec, probe).overclaim_violations
        for key in spec["gold"]["rel_tol"]:
            assert not grade_task(spec, dict(ans, values={**vals, key: vals[key] + .01})).passed
    controls = dict(adversarial=bad, naive=build_naive_baseline_submission(apex),
                    constant=dict(answers=constant), linear=dict(answers=linear))
    for name, submission in controls.items():
        report = grade_submission(apex, submission)
        assert report.passed_tasks == 0, name
        if name == "adversarial":
            assert all(r.overclaim_violations and r.conservation_violations for r in report.results)
        if name == "linear":
            assert all(any(c.name.startswith("num:") and not c.passed for c in r.checks) for r in report.results)
        print(f"Apex {name} 0/4")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain verification checks.")
    paths = [BASE / name for name in ("suite.json", "examples/gold.json", "examples/adversarial_overclaim.json")]
    before = [p.read_bytes() for p in paths]
    suite, gold, bad = map(json.loads, before)
    legacy = suite["tasks"][:31]
    legacy_ids = [t["id"] for t in legacy]
    ids = list(IDS.values())
    assert len(set(legacy_ids)) == 31 and legacy_ids[0] == "B1_POLE" and legacy_ids[-1].startswith("pol_x14_")
    assert [t["id"] for t in suite["tasks"][31:]] in ([], ids)
    for submission in (gold, bad):
        assert list(submission["answers"]) in (legacy_ids, legacy_ids + ids)
    with TemporaryDirectory(dir=BASE) as temp:
        out = Path(temp)
        specs, positive, negative = zip(tautomer_panel(out), ribose_panel(out),
                                        slippage_panel(out), chromatin_panel(out))
        suite.update(version="0.5.0", tasks=legacy + list(specs))
        gold["answers"].update(zip(ids, positive, strict=True))
        bad["answers"].update(zip(ids, negative, strict=True))
        verify(out, suite, gold, bad)
        for path, obj, raw in zip(paths, (suite, gold, bad), before, strict=True):
            encoded = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
            # Compare the complete indented block of 31 entries, including separators.
            block = legacy if obj is suite else {k: obj["answers"][k] for k in legacy_ids}
            body = json.dumps(block, indent=2).splitlines()[1:-1]
            prefix = "\n".join("  " + line for line in body).encode()
            assert prefix in raw and prefix in encoded, f"Legacy formatting changed in {path}"
            (out / path.name).write_bytes(encoded)
        assert before == [p.read_bytes() for p in paths], "Concurrent update, rerun the builder"
        for tid in ids:
            (out / (tid + ".tsv")).replace(BASE / "data" / (tid + ".tsv"))
        for path in paths:
            (out / path.name).replace(path)
    print("Legacy tasks and both answer sets byte-identical 31/31")


if __name__ == "__main__":
    main()
