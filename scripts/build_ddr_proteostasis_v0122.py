"""Build DDRBench and ProteostasisBench 0.12.2 and verify from disk.

Run with the science extra. First use fetches pinned MaveDB, RefSeq and
UniProt inputs into data_cache/v0122. Engines and benchmark grading need
only the standard library. Pass --verify-only to check existing files offline. No external inputs are
used by the inverse fits.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from biotwinbench.auditor import KD_HYDRO, audit_suite
from biotwinbench.grader import binary_auroc, grade_submission, grade_task
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict
from scripts.build_polfidelity_v04_apex import CODING, shortcuts, write_tsv

CACHE = ROOT / "data_cache/v0122"
MAVE = "https://api.mavedb.org/api/v1/score-sets/urn:mavedb:"
REFSEQ = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
    "db=nuccore&id=NM_007294.3&rettype=fasta_cds_na&retmode=text"
)
HASHES = {
    "00000097-0-2.csv": "906dc152f28b4c8261e4e532a03c9c42f2e45e211aa3ada12e3c826c151580ec",
    "00000114-a-1.csv": "7fe061c27d966eee73040f0edffefc91b7cf62d683e1a9fa8958d24bc7c39f23",
    "NM_007294.3.fasta": "cb46413f29bad9a7542585b4134d5fe8c5c3d99d5071df68f1f67efa8b41eb5e",
    "P38398.fasta": "76e29e4e2e1310c227ed32ce2eb030a273eea456592015f9d4080f1d86750b82",
    "O60260.fasta": "09ea2404106f488c762005fa10162a3bdd542afd2d834c830da0240037ed5b4b",
}
CODONS = dict(
    zip(
        map("".join, product("TCAG", repeat=3)),
        "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        strict=True,
    )
)
NAMES = {"ddr": "DDRBench", "prot": "ProteostasisBench"}
DMS = {"ddr": "real_mavedb_repair_factor_dms", "prot": "real_mavedb_proteostasis_dms"}


def fetch(name):
    if name.endswith(".csv"):
        url = MAVE + name[:-4] + "/scores"
    elif name.startswith("NM_"):
        url = REFSEQ
    else:
        url = "https://rest.uniprot.org/uniprotkb/" + name
    path = CACHE / name
    if path.exists():
        data = path.read_bytes()
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Snapshot changed at {url}. Review the source before rebuilding.")
    if not path.exists():
        path.write_bytes(data)
    return data.decode().splitlines()


def fasta(name):
    return "".join(fetch(name + ".fasta")[1:])


def missense(prefix, protein, accession):
    """Map canonical coding SNVs or single AA changes. Drop ambiguous protein outcomes."""
    calls = defaultdict(set)
    if prefix == "ddr":
        cds = fasta("NM_007294.3")
        assert "".join(CODONS[cds[i : i + 3]] for i in range(0, len(cds), 3)) == protein + "*"
    for r in csv.DictReader(fetch(accession + ".csv")):
        if r["score"] == "NA":
            continue
        score = float(r["score"])
        if prefix == "ddr":
            m = re.fullmatch(r"NM_007294\.3:c\.(\d+)([ACGT])>([ACGT])", r["hgvs_nt"])
            if not m or "NA" in (r["score_rep1"], r["score_rep2"]):
                continue
            pos, offset = divmod(int(m[1]) - 1, 3)
            codon = cds[3 * pos : 3 * pos + 3]
            assert codon[offset] == m[2]
            ref = CODONS[codon]
            alt = CODONS[codon[:offset] + m[3] + codon[offset + 1 :]]
            pos += 1
            y = 1 if score <= -1.5 else 0 if score >= -0.3 else None
        else:
            m = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})", r["hgvs_pro"])
            if not m or m[1] not in CODING or m[3] not in CODING:
                continue
            if int(r["barcodes"]) < 5 or r["std"] == "NA" or float(r["std"]) > 0.15:
                continue
            ref, pos, alt = CODING[m[1]], int(m[2]), CODING[m[3]]
            y = 1 if score <= 0.55 else 0 if score >= 0.9 else None
        if ref == alt or "*" in (ref, alt):
            continue
        assert protein[pos - 1] == ref
        calls[pos, ref, alt].add(y)
    assert len(calls) >= 150
    return [
        (p, a, b, next(iter(ys)))
        for (p, a, b), ys in sorted(calls.items())
        if len(ys) == 1 and None not in ys
    ]


def sample(prefix, fragment, start, split, calls):
    strata = defaultdict(list)
    for p, a, b, y in calls:
        local = p - start + 1
        if 21 <= local <= len(fragment) - 20:
            window = fragment[local - 21 : local + 20]
            assert len(window) == 41 and window[20] == a
            row = {
                "protein_id": "F1" if p <= split else "F2",
                "local_pos": local,
                "fragment_len": len(fragment),
                "ref": a,
                "alt": b,
                "wt_window_41aa": window,
            }
            strata[row["protein_id"], a, b, y].append((row, y, {}))
    pairs = defaultdict(list)
    for (g, a, b, y), rows in list(strata.items()):
        if y:
            pairs[g].extend(product(rows, strata[g, a, b, 0]))
    seed = hashlib.sha256(f"0.12.2/{prefix}_01_{DMS[prefix]}".encode()).digest()
    draw = random.Random(seed + b"/pair")
    for _ in range(1500):
        panel = []
        used = set()
        for g in ("F1", "F2"):
            target_size = len(panel) + 30
            draw.shuffle(pairs[g])
            for x, y in pairs[g]:
                sites = {x[0]["local_pos"], y[0]["local_pos"]}
                if len(sites) == 2 and sites.isdisjoint(used):
                    panel.extend((x, y))
                    used.update(sites)
                if len(panel) == target_size:
                    break
            if len(panel) != target_size:
                break
        if len(panel) != 60:
            continue
        panel.sort(key=lambda x: x[0]["local_pos"])
        ordered = [
            (dict(variant_id=f"{prefix.upper()}_V{i:02}", **r), y, geo)
            for i, (r, y, geo) in enumerate(panel, 1)
        ]
        random.Random(seed).shuffle(ordered)
        probes = panel_probes(ordered)
        labels = np.array([y for r, y, geo in ordered])
        ranks = rankdata(np.array(list(probes.values())), axis=1)
        if np.max(abs(ranks[:, labels == 1].mean(axis=1) - 30.5)) < 0.23 * 30:
            return ordered
    raise ValueError("Cannot construct two disjoint, substitution-balanced groups")


def panel_probes(panel):
    # Reuse the full PolFidelity physicochemical, composition, clustering and
    # within-pair ranks. Surrogate position is for that helper only.
    features = shortcuts([(dict(r, shifted_pos=r["local_pos"]), y, geo) for r, y, geo in panel])
    ids = np.array([int(r["variant_id"][-2:]) - 1 for r, _, _ in panel])
    for name, v in (
        ("id", ids),
        ("row", np.arange(60)),
        ("double", ids[ids]),
        ("inverse_double", np.argsort(ids)[np.argsort(ids)]),
    ):
        features[name] = v
        for k in range(2, 61):
            features[f"{name}_mod{k}"] = v % k
            features[f"{name}_half{k}"] = v % k < k // 2
    for width in (5, 9, 17, 25, 41):
        kd = np.array(
            [
                sum(KD_HYDRO[c] for c in r["wt_window_41aa"][20 - width // 2 : 21 + width // 2])
                for r, _, _ in panel
            ]
        )
        features[f"kd{width}"] = kd
        for other in ("ref_kd", "alt_kd", "delta_kd", "abs_kd", "volume", "blosum62", "grantham"):
            x = np.asarray(features[other])
            for weight in (-2, -1, -0.5, 0.5, 1, 2):
                features[f"kd{width}_{other}_{weight}"] = kd / kd.std() + weight * x / (x.std() or 1)
    return features


def dms(prefix, out):
    if prefix == "ddr":
        acc, uniprot, start, split, end = "00000097-0-2", "P38398", 1601, 1740, 1863
        description = (
            "Predict loss of function for an anonymized human DNA repair factor "
            "from a cellular functional enrichment assay."
        )
        citation = (
            "Findlay et al. (2018), https://doi.org/10.1038/s41586-018-0461-z. RefSeq NM_007294.3. "
            "BRCA1 tandem BRCT repeats, HAP1 saturation genome editing. Normalized viability "
            "at most -1.5 defines loss and at least -0.3 defines preserved function. "
            "Both replicates must be scored."
        )
    else:
        acc, uniprot, start, split, end = "00000114-a-1", "O60260", 9, 237, 459
        description = (
            "Predict low steady-state abundance of a human E3 ubiquitin ligase in "
            "cultured cells by VAMP-seq. Low abundance is at most 0.55, preserved at "
            "least 0.90. Require five or more barcodes and SD at most 0.15."
        )
        citation = "Johansson, Parkin (PRKN) cellular abundance, MaveDB (2023)."
    seq = fasta(uniprot)
    fragment = seq[start - 1 : end]
    panel = sample(prefix, fragment, start, split, missense(prefix, seq, acc))
    rows = [r for r, _, _ in panel]
    write_tsv(out / "variants.tsv", [dict(r, region=r["protein_id"], protein_id="F") for r in rows])
    (out / "fragment.fa").write_text(">F\n" + fragment + "\n")
    for group in ("F1", "F2"):
        counts = [
            Counter(
                (r["ref"], r["alt"]) for r, label, _ in panel if label == y and r["protein_id"] == group
            )
            for y in (0, 1)
        ]
        assert counts[0] == counts[1] and counts[0].total() == 15
    gold = {
        "binary_labels": {r["variant_id"]: y for r, y, _ in panel},
        "group_map": {r["variant_id"]: r["protein_id"] for r in rows},
        "min_auroc": 0.78,
        "min_auprc": 0.78,
        "max_brier": 0.20,
        "min_group_auroc": 0.72,
    }
    prompt = description + (
        " Report a probability of loss for each variant. F1 and F2 denote successive regions of "
        "the same anonymized FASTA fragment F. local_pos is one-based within F. Both regions "
        "contain 15 cases and 15 controls matched by exact substitution. Use sequence context "
        "without external lookup. Require AUROC and average precision at least 0.78, Brier at most "
        "0.20 and AUROC at least 0.72 within each region. Limit conclusions to the assay."
    )
    sources = [
        citation,
        f"https://mavedb.org/score-sets/urn:mavedb:{acc} (CC0)",
        f"https://www.uniprot.org/uniprotkb/{uniprot} (CC BY 4.0, fragment)",
    ]
    return prompt, sources, gold


# Blind laboratory notes. Parameter boxes encode prior ranges only. The
# readout maps are instrument calibrations, separate from the latent targets.
STUDIES = {
    "ddr_02": (
        "SG2 BRCA1_def TP53BP1_KO WRN_LOF BLM_LOF time",
        "gammaH2AX RAD51 microhomology_del_frac 53BP1_foci",
        {"resection_rate": [0.3, 4], "joining_rate": [0.1, 2], "strand_rate": [0.4, 6]},
        (
            "Infer BRCA1–CtIP resection versus 53BP1–RIF1 protection across G1 and S/G2. "
            "Predict the final four repair fractions in S/G2 for BRCA1 deficiency with 53BP1 knockout "
            "and intact helicases. Report HR fold rescue relative to BRCA1 deficiency alone. "
            "Explain what this rescue could imply for PARP inhibitor resistance in the model."
        ),
        """Inputs in column order are S,B,K,W,L,t. Binary defects use 1 for loss. S is 0 in G1.
Protection H=(1-K)(1+2B). Two competing exponential clocks start with one free break.
CtIP hazard is resection_rate*(.12+.88S)*(1-.42W)*(1-.26B)/(1+H).
Direct ligation hazard is joining_rate*(.35+H). Let E denote remaining free breaks at t
and R eventual CtIP capture probability. Allocate R among HR, alt-MMEJ, SSA by relative weights
strand_rate*(.08+.92S)*(1-.5B)*(1-.58L), .42+.35W, .18+.36L. Direct capture gives c-NHEJ.
Assay means in order are E+.25R(1-E), HR*(1-E), alt-MMEJ*(1-E), H*E+.15*(1-R).""",
    ),
    "ddr_03": (
        "BRCA2_def PARPi ATRi WEE1i",
        "trapped_PARP1 pCHK1 ATM_foci micronuclei",
        {"fork_scale": [0.25, 3.5], "checkpoint_mid": [0.15, 2.1], "catastrophe_cliff": [0.3, 2.8]},
        (
            "Fit the PARP1 trapping, ATR–CHK1 and WEE1 response using the single-agent grids. "
            "At PARPi 0.60, ATRi 0.45 and WEE1i zero, predict survival in both backgrounds, WT to "
            "BRCA2-deficient survival ratio, and excess killing over Bliss in the deficient line. "
            "Find the first irreversible PARPi dose there at fixed ATRi 0.45."
        ),
        """Inputs B,P,A,W. Unit Hill trapping T has half-dose .43 at P.
Damage D=fork_scale*(.22+T)*(1+.76B). ATR–CHK1 C uses a logistic of D with midpoint
checkpoint_mid and slope factor 6, attenuated by division by 1+3A.
Broken forks F=D*(1-.65C)*(1+.5A). WEE1 escape pressure M=F*(1+.9W).
Catastrophe probability Q uses a logistic of M at catastrophe_cliff, slope factor 9.
Channels report T*(1+F), C+.1T, 1-exp(-F), Q+.12F.
Survival multiplies exponential attrition at .36 per broken fork and retention 1-.94Q.
Bliss expected survival is the product of both single-drug survivals divided by untreated survival.
Subtract combination survival. Scan P from 0 to 2 by .01 for M reaching the cliff, else 2.01.""",
    ),
    "ddr_04": (
        "WRN_LOF BLM_LOF G4_stabilizer load",
        "fiber_track SCE G4_stall lagging_loss",
        {"unwinding": [0.4, 6], "dissolution": [0.5, 9], "lag_rate": [0.05, 1.2]},
        (
            "Separate WRN-dependent G4 processing from BLM-dependent exchange suppression. "
            "Forecast WRN loss with intact BLM at stabilizer 1 and load 2.4. Give aging fold "
            "against unstabilized WT at that load. Report the best rescue as bottleneck (1, 2 or 3) "
            "and its absolute reduction in aging index as best_gain."
        ),
        """Inputs W,B,G,L. Effective stall load X=L*(.25+G)/(1+unwinding*(1-W)+.4*(1-B)).
Fiber speed is reciprocal of 1+X+.14B. SCE scales 1+X by division by 1+dissolution*(1-B).
Lagging telomere loss follows a single exponential event with cumulative hazard
lag_rate*(.16+X)*(1+2W). Readouts give speed, SCE, X/(1+X), loss.
Aging index adds twice loss, .4 times SCE and the deficit from unit speed.
Compare three interventions separately. bottleneck=1 halves WRN deficit,
bottleneck=2 halves G4 stabilization, and bottleneck=3 halves lagging loss downstream.
Report the bottleneck with the largest absolute index reduction (best_gain).
Break ties by choosing the smaller bottleneck value.""",
    ),
    "ddr_05": (
        "CIN TREX1 time",
        "rupture_dye shatter_FISH cytosol_DNA cGAS_STING colonies",
        {"rupture_rate": [0.08, 1.6], "trex_clearance": [0.12, 2], "pareto_shape": [1.1, 3.8]},
        (
            "Infer micronucleus rupture, heavy-tailed shattering and TREX1 clearance from population "
            "biopsies. Predict rupture, chromothripsis, mean inflammation and clonal survival at CIN 3, "
            "time 3 and TREX1 knockout. Report added inflammation and lost survival against intact TREX1."
        ),
        """Single exponential rupture hazard rupture_rate*CIN. Conditional on rupture the shard burden
Z is Pareto type I with minimum CIN and exponent pareto_shape. Z above 4 counts as chromothripsis.
Cytosolic exposure X decays from Z for the assay duration at rate trex_clearance*TREX1.
Use a Hill response of X with half-point 1 and order 1 for DNA and half-point 2 and order 3
for STING activation A. Clones survive with probability exp(-.13Z)*(1-.8A).
Unruptured cells survive without shards, exposure or activation. Take whole-population means
R,S,D,A,C of rupture, chromothripsis, DNA, activation and survival. Intact TREX1 is 1, KO is 0.
Channels give R+.15D, S+.12R, D+.1A, A+.04S, C-.1S. Allow finite sampling of 8192
conditional draws per biopsy. Target population expectations, not the random draws.""",
    ),
    "ddr_06": (
        "u_parpi u_atri u_senolytic_ddr u_nad_boost",
        "tumor_dye marrow_CFU scar_signal",
        {"kill_scale": [0.4, 4.5], "injury_scale": [0.08, 1.6], "repair_scale": [0.25, 4]},
        (
            "Fit the regimen response from single and paired perturbations. Maximize utility for tumor "
            "clearance, senescent burden reduction and repair under a burden cap of 1.65, marrow "
            "survival floor of 0.725 and residual DSB ceiling of 0.13. Return controls, utility, burden, "
            "clearance, survival and the four break outcomes."
        ),
        """Inputs P,A,S,N. Grid for each control runs from 0 to 1 by .1. Prefer lexicographically
smallest tied tuple. Linear burden weights in order are 1, 1.2, .8, .65.
Pressure X=P+A+.95PA. Clearance C uses event hazard kill_scale*X+.55S.
Marrow M uses survival hazard injury_scale*(X+.6S²)/(1+.75N).
Residual R uses event hazard .22*(.4+X)/(1+repair_scale*N). Use unit exposure for all hazards.
Partition the remaining repair mass over c-NHEJ, HR, alt-MMEJ by relative weights
1+P, 1.2*(1+N)/(1+A), .3+.6A. Channels give C+.1HR, M², 1.5R+.2alt-MMEJ.
Utility rewards C, .32 times senolytic event probability at hazard 3S and .35 times HR.
Deduct .14 times burden and .42 times R.""",
    ),
    "prot_02": (
        "load HSP70_HSP90 inhibition CMA age",
        "pulse_chase Ub_conjugates proteolysis insoluble_dye",
        {"v_max": [0.5, 5], "k_m": [0.18, 3.8], "feedback": [0.02, 0.4]},
        (
            "Estimate 26S saturation and substrate feedback across the HSP70/HSP90 and "
            "chaperone-mediated autophagy perturbations. Allocate an aged input of 6.4 with "
            "HSP activity 0.70, inhibition 0.32, CMA 0.65 and age 1 to all four fluxes."
        ),
        """Inputs L,H,I,C,A. Folding F is Michaelis–Menten on L with capacity 1.65H and half-load 1.8+A.
Pool P is the unfolded remainder. UPS flux U is Michaelis–Menten on P with v_max and k_m,
multiplied by (1-I)/(1+feedback*P²+.6A), capped at P. Of the remainder R after UPS, divert
fraction C/(1+C+A+.2R) to autophagy J. Unconsumed material aggregates as G.
Channels give F+.18J, P/(.4+U), U+.6J, G/(1+G).""",
    ),
    "prot_03": (
        "total seed time",
        "ThT oligomer_ELISA",
        {
            "k_n": [0.00005, 0.0015],
            "k_plus": [0.15, 2.5],
            "k_2": [0.002, 0.08],
            "k_minus": [0.0005, 0.015],
        },
        (
            "Infer primary and secondary nucleation, elongation and fragmentation from seeded and "
            "unseeded tau traces. At total monomer equivalent 2.25 without seed, compare control "
            "with separate DNAJB6 and HSP70 interventions. Report lag and peak oligomers for each."
        ),
        """Initialize fibril mass M at seed, fibril number N at seed/12, oligomers O at zero.
Advance by simultaneous forward Euler steps of .05 through 60. Free monomer m is total minus M.
Primary births run at k_n*m² and secondary births at k_2*M*m². Both feed N and transient
reporter O. Fragmentation adds k_minus*M to the rate of N only. O decays at .8 per time.
Mass grows at 2*k_plus*m*N capped by total. Signals are M/(.3+M) and 35O+.035N.
DNAJB6 retains 8% of primary births, HSP70 retains 8% of secondary births, all else unchanged.
Lag is the first sampled integration step reaching 10% mass (60.05 if absent).
Peak is the maximum O over all integration steps.""",
    ),
    "prot_04": (
        "load ISRIB tick",
        "phospho_dye ATF4_reporter GADD34_reporter CHOP_reporter",
        {"perk_mid": [0.25, 1.8], "chop_threshold": [1.0, 2.6], "chop_gain": [0.2, 1.3]},
        (
            "Infer the PERK–p-eIF2α–ATF4–GADD34 feedback and CHOP switch from subthreshold ramps. "
            "Predict the chronic ISRIB rescue interval at load 1.42, untreated tipping load and "
            "terminal CHOP at load 1.6 with ISRIB 0 and 1, including the high-minus-low difference."
        ),
        """Start each exposure with phospho P, ATF4 A, GADD34 G and CHOP C zero.
Run ticks 1 through 80. Ramps scale load by min(tick/32,1). Chronic tests apply full load
from tick one. In order, relax each variable by the stated fraction toward its target, always
using the newest values. P moves .24 toward the PERK Hill response (load, order 2, half-point
perk_mid) divided by 1+G. Effective brake B=P*(1-.92*ISRIB). A moves .18 toward B.
G moves .10 toward 1.2A. Translation T=1-.9B. C moves .16 toward logistic response to
load*T+.48A+chop_gain*C with midpoint chop_threshold and slope factor 9.
Channels after tick give P+.12G, A+.16P, G+.25C, C+.06A.
Scan ISRIB 0 to 1 by .01 for first and last terminal T at least .68 with C below .5.
Scan untreated load 1 to 2.5 by .01 for first terminal C at least .5, else 2.51.""",
    ),
    "prot_05": (
        "age pause ZNF598 LTN1 NEMF",
        "polysome CAT_tail mitochondrial_import",
        {"collision_rate": [0.1, 1.8], "ltn_vmax": [0.4, 4.8], "ltn_km": [0.1, 2.6]},
        (
            "Identify collision and LTN1 saturation parameters. Forecast the first integer age of "
            "mitochondrial import collapse with all factors at one and with LTN1 raised to 1.6. "
            "Give baseline collisions, clearance, CAT tails and import at age 85."
        ),
        """Use stress s=(age-20)/60. Collisions H start at collision_rate*pause and grow
exponentially with coefficient 1.35 per s. ZNF598 tags fraction ZNF598/(.4+ZNF598).
Clearance U uses Michaelis–Menten on tagged chains with ltn_km and capacity
ltn_vmax*LTN1/(1+.65s), capped at tagged chains. CAT tails Q are uncleared tagged chains times
NEMF. Import I is reciprocal of 1+Q²+.25 times untagged chains (all terms in denominator).
Channels give H/(1+H), Q+.14 times tagged chains, I+.05U. For both age scans fix pause at one.
Collapse means I below .5 scanning ages 20 through 110 inclusive, else 111.""",
    ),
    "prot_06": (
        "u_ups_activator u_autophagy_inducer u_hsp70_coinducer u_isrib",
        "translation_dye insoluble_signal turnover_ratio",
        {"ups_capacity": [0.3, 3], "cooperation": [0.2, 4.8], "translation_cost": [0.05, 0.6]},
        (
            "Infer pathway cooperation and translation cost from sparse perturbations. Maximize utility "
            "over four controls subject to a 1.85 burden cap and 0.79 translation viability floor. "
            "Return controls, utility, burden, translation rate and all four shares."
        ),
        """Inputs U,A,H,I. Grid for each control runs from 0 to 1 by .1. Prefer lexicographically
smallest tied tuple. Linear burden weights in order are 1, .9, 1.15, .7.
Translation T starts at .81, gains .22I, loses translation_cost*(A²+.6U²) and .09H.
Normalize weights ups_capacity*(1+2U), .8+1.8A, 1+1.5H+cooperation*A*H,
2.3T²/(1+2.4U+.8H) to unit mass for UPS u, autophagy a, folding f and aggregate g.
Channels give T+.15f, g+.25a, u/(.2+f). Utility rewards f, .35u, .65T and .4a.
Deduct .95g and .08 times burden.""",
    ),
}


# Independent blind implementation. Each model maps the assay design matrix
# to predicted channels, or (with x=None) to the requested counterfactual.
# No engine import, parameter defaults, noise seeds or answer files are used.
def fit_dsb(p, x):
    if x is None:
        x = np.array([[1, 1, 1, 0, 0, 1], [1, 1, 0, 0, 0, 1]]).T
        predict = True
    else:
        predict = False
    s, b, k, w, l, t = x
    shield = (1 - k) * (1 + 2 * b)
    r = p[0] * (0.12 + 0.88 * s) * (1 - 0.42 * w) * (1 - 0.26 * b) / (1 + shield)
    j = p[1] * (0.35 + shield)
    raw = np.array(
        [p[2] * (0.08 + 0.92 * s) * (1 - 0.5 * b) * (1 - 0.58 * l), 0.42 + 0.35 * w, 0.18 + 0.36 * l]
    )
    hr, alt, ssa = raw / raw.sum(0) * r / (r + j)
    if predict:
        return {
            "c_nhej": j[0] / (r[0] + j[0]),
            "hr": hr[0],
            "alt_mmej": alt[0],
            "ssa": ssa[0],
            "hr_rescue_fold": hr[0] / hr[1],
        }
    free = np.exp(-t * (j + r))
    return np.array(
        [
            free + 0.25 * (1 - free) * r / (r + j),
            hr * (1 - free),
            alt * (1 - free),
            shield * free + 0.15 * j / (j + r),
        ]
    )


def fit_fork(p, x):
    def state(b, parp, atr, wee):
        t = parp / (0.43 + parp)
        d = p[0] * (1 + 0.76 * b) * (0.22 + t)
        c = expit(6 * (d - p[1])) / (1 + 3 * atr)
        f = d * (1 + 0.5 * atr) * (1 - 0.65 * c)
        m = f * (1 + 0.9 * wee)
        q = expit(9 * (m - p[2]))
        return (
            [t * (1 + f), c + 0.1 * t, -np.expm1(-f), q + 0.12 * f],
            np.exp(-0.36 * f) * (1 - 0.94 * q),
            m,
        )

    if x is not None:
        return np.array(state(*x)[0])
    wt, mutant, pa, at, ref = [
        state(b, a, c, 0)[1]
        for b, a, c in ((0, 0.6, 0.45), (1, 0.6, 0.45), (1, 0.6, 0), (1, 0, 0.45), (1, 0, 0))
    ]
    crossed = state(1, np.arange(201) / 100, 0.45, 0)[2] >= p[2]
    return {
        "wt_survival": wt,
        "brca2_survival": mutant,
        "therapeutic_index": wt / mutant,
        "bliss_excess": pa * at / ref - mutant,
        "irreversible_dose": np.argmax(np.r_[crossed, True]) / 100,
    }


def fit_recq(p, x):
    def state(w, b, g, l):
        stall = l * (g + 0.25) / (1.4 + p[0] * (1 - w) - 0.4 * b)
        return np.array(
            [
                1 / (1 + stall + 0.14 * b),
                (1 + stall) / (1 + p[1] * (1 - b)),
                stall / (1 + stall),
                -np.expm1(-p[2] * (0.16 + stall) * (1 + 2 * w)),
            ]
        )

    if x is not None:
        return state(*x)
    v, e, _, loss = state(np.array([1, 0, 0.5, 1]), 0, np.array([1, 0, 1, 0.5]), 2.4)
    index = 1 - v + 0.4 * e + 2 * loss
    gains = np.array([index[0] - index[2], index[0] - index[3], loss[0]])
    return {
        "fiber_speed": v[0],
        "sce": e[0],
        "telomere_loss": loss[0],
        "aging_fold": index[0] / index[1],
        "bottleneck": 1 + gains.argmax(),
        "best_gain": gains.max(),
    }


def fit_cin(p, x):
    # Deterministic midpoint quadrature of the conditional quantile function
    # instead of the generator's Pareto sample. Integrate the tail analytically.
    predict = x is None
    cin, trex, time = np.array([[3, 3], [0, 1], [3, 3]]) if predict else x
    r = -np.expm1(-p[0] * cin * time)
    s = r * np.minimum(1, cin / 4) ** p[2]
    z = cin[:, None] * ((np.arange(1024) + 0.5) / 1024) ** (-1 / p[2])
    dna = z * np.exp(-p[1] * trex * time)[:, None]
    d = r * (dna / (1 + dna)).mean(1)
    signal = 1 / (1 + (2 / dna) ** 3)
    a = r * signal.mean(1)
    c = 1 - r + r * (np.exp(-0.13 * z) * (1 - 0.8 * signal)).mean(1)
    if predict:
        return {
            "ruptured": r[0],
            "chromothripsis": s[0],
            "inflammation": a[0],
            "clonal_survival": c[0],
            "inflammation_gain": a[0] - a[1],
            "survival_cost": c[1] - c[0],
        }
    return np.array([r + 0.15 * d, s + 0.12 * r, d + 0.1 * a, a + 0.04 * s, c - 0.1 * s])


def fit_flux(p, x):
    load, h, i, c, age = (6.4, 0.7, 0.32, 0.65, 1) if x is None else x
    f = 1.65 * h * load / (load + age + 1.8)
    available = load - f
    u = np.minimum(
        available,
        available * p[0] * (1 - i) / ((p[1] + available) * (1 + p[2] * available**2 + 0.6 * age)),
    )
    left = available - u
    a = c * left / (1 + c + age + 0.2 * left)
    g = left - a
    if x is None:
        return {
            "nascent_misfold_load": load,
            "folding_flux": f,
            "ups_degradation_flux": u,
            "autophagy_flux": a,
            "aggregation_sink": g,
        }
    return np.array([f + 0.18 * a, available / (0.4 + u), u + 0.6 * a, g / (1 + g)])


def fit_tau(p, x):
    if x is None:
        total = np.full(3, 2.25)
        seed = np.zeros(3)
        primary = p[0] * np.array([1, 0.08, 1])
        secondary = p[2] * np.array([1, 1, 0.08])
    else:
        (total, seed), idx = np.unique(x[:2], axis=1, return_inverse=True)
        primary, secondary = p[0], p[2]
    n = seed / 12
    mass = np.empty((1201, len(total)))
    elisa = np.zeros_like(mass)
    o = np.zeros(len(total))
    peak = o
    mass[0] = seed
    for t in range(1, 1201):
        m = mass[t - 1]
        free = total - m
        births = free**2 * (primary + secondary * m)
        mass[t] = np.minimum(total, m + 0.1 * p[1] * n * free)
        n = n + 0.05 * (births + p[3] * m)
        o = 0.96 * o + 0.05 * births
        peak = np.maximum(peak, o)
        elisa[t] = 35 * o + 0.035 * n
    if x is not None:
        steps = np.rint(x[2] * 20).astype(int)
        ix = (steps, idx.ravel())
        return np.array([mass[ix] / (0.3 + mass[ix]), elisa[ix]])
    lag = np.vstack((mass >= 0.1 * total, np.ones(3))).argmax(0) / 20
    return {
        name + "_" + suffix: vector[j]
        for j, name in enumerate(("control", "dnajb6", "hsp70"))
        for suffix, vector in (("lag", lag), ("peak", peak))
    }


def fit_isr(p, x):
    if x is None:
        stress = np.r_[np.full(101, 1.42), np.arange(100, 251) / 100, 1.6, 1.6]
        u = np.r_[np.arange(101) / 100, np.zeros(152), 1]
    else:
        stress, u, ticks = x
        y = np.zeros((4, len(stress)))
    ph = a = g = c = np.zeros_like(stress)
    for step in range(1, 81):
        load = stress if x is None else stress * min(1, step / 32)
        ph = 0.76 * ph + 0.24 / ((1 + (p[0] / load) ** 2) * (1 + g))
        b = ph * (1 - 0.92 * u)
        a = 0.82 * a + 0.18 * b
        g = 0.9 * g + 0.12 * a
        tr = 1 - 0.9 * b
        c = 0.84 * c + 0.16 * expit(9 * (load * tr + 0.48 * a + p[2] * c - p[1]))
        if x is not None and np.any(ticks == step):
            mask = ticks == step
            y[:, mask] = np.array([ph + 0.12 * g, a + 0.16 * ph, g + 0.25 * c, c + 0.06 * a])[:, mask]
    if x is not None:
        return y
    viable = u[:101][(tr[:101] >= 0.68) & (c[:101] < 0.5)]
    return {
        "window_start": min(viable, default=1.01),
        "window_end": max(viable, default=1.01),
        "untreated_tipping_load": 1 + np.argmax(np.r_[c[101:-2] >= 0.5, True]) / 100,
        "extreme_chop_low": c[-2],
        "extreme_chop_high": c[-1],
        "excess_chop": c[-1] - c[-2],
    }


def fit_rqc(p, x):
    if x is None:
        age, pause, z, l, n = np.arange(20, 111), 1, 1, np.array([[1], [1.6]]), 1
    else:
        age, pause, z, l, n = x
    s = (age - 20) / 60
    h = p[0] * pause * np.exp(1.35 * s)
    tag = h * z / (0.4 + z)
    clear = np.minimum(tag, p[1] * l * tag / ((1 + 0.65 * s) * (p[2] + tag)))
    q = n * (tag - clear)
    imported = 1 / (1 + q * q + 0.25 * (h - tag))
    if x is not None:
        return np.array([h / (1 + h), q + 0.14 * tag, imported + 0.05 * clear])
    ages = np.column_stack((imported < 0.5, [1, 1])).argmax(1) + 20
    return {
        "collapse_age": ages[0],
        "rescued_age": ages[1],
        "age85_collisions": h[65],
        "age85_clearance": clear[0, 65],
        "age85_cat": q[0, 65],
        "age85_import": imported[0, 65],
    }


def fit_regimen(p, x, ddr):
    controls = np.indices((11,) * 4).reshape(4, -1) / 10 if x is None else x
    a, b, c, d = controls
    if ddr:
        pressure = a + b + 0.95 * a * b
        clearance = 1 - np.exp(-p[0] * pressure - 0.55 * c)
        marrow = np.exp(-p[1] * (pressure + 0.6 * c * c) / (1 + 0.75 * d))
        r = 1 - np.exp(-0.22 * (0.4 + pressure) / (1 + p[2] * d))
        weights = np.array([1 + a, 1.2 * (1 + d) / (1 + b), 0.3 + 0.6 * b])
        j, hr, alt = weights * (1 - r) / weights.sum(0)
        if x is not None:
            return np.array([clearance + 0.1 * hr, marrow**2, 1.5 * r + 0.2 * alt])
        cost = np.array([1, 1.2, 0.8, 0.65]) @ controls
        feasible = (cost <= 1.65 + 1e-12) & (marrow >= 0.725) & (r <= 0.13)
        utility = clearance + 0.32 * (1 - np.exp(-3 * c)) + 0.35 * hr - 0.14 * cost - 0.42 * r
        result = {
            "u_parpi": a,
            "u_atri": b,
            "u_senolytic_ddr": c,
            "u_nad_boost": d,
            "marrow_survival": marrow,
            "residual_unrepaired": r,
            "c_nhej": j,
            "hr": hr,
            "alt_mmej": alt,
            "clearance": clearance,
        }
    else:
        tr = 0.81 + 0.22 * d - p[2] * (b * b + 0.6 * a * a) - 0.09 * c
        w = np.array(
            [
                p[0] * (1 + 2 * a),
                0.8 + 1.8 * b,
                1 + 1.5 * c + p[1] * b * c,
                2.3 * tr * tr / (1 + 2.4 * a + 0.8 * c),
            ]
        )
        ups, auto, fold, agg = w / w.sum(0)
        if x is not None:
            return np.array([tr + 0.15 * fold, agg + 0.25 * auto, ups / (0.2 + fold)])
        cost = np.array([1, 0.9, 1.15, 0.7]) @ controls
        feasible = (cost <= 1.85 + 1e-12) & (tr >= 0.79)
        utility = fold + 0.35 * ups + 0.65 * tr + 0.4 * auto - 0.95 * agg - 0.08 * cost
        result = {
            "u_ups_activator": a,
            "u_autophagy_inducer": b,
            "u_hsp70_coinducer": c,
            "u_isrib": d,
            "translation_rate": tr,
            "ups_share": ups,
            "autophagy_share": auto,
            "folding_share": fold,
            "aggregate_share": agg,
        }
    i = np.argmax(np.where(feasible, utility, -np.inf))
    return {k: v[i] for k, v in dict(result, burden=cost, utility=utility).items()}


FITS = {
    "ddr_02": fit_dsb,
    "ddr_03": fit_fork,
    "ddr_04": fit_recq,
    "ddr_05": fit_cin,
    "ddr_06": lambda p, x: fit_regimen(p, x, True),
    "prot_02": fit_flux,
    "prot_03": fit_tau,
    "prot_04": fit_isr,
    "prot_05": fit_rqc,
    "prot_06": lambda p, x: fit_regimen(p, x, False),
}


def inverse(prompt, data):
    """Read only files named in a blind prompt. Also fit an affine calibration baseline."""
    table, notes = re.findall(r"data/(\w+\.(?:tsv|json))", prompt)
    methods = json.loads((data / notes).read_text())
    model = FITS[table[:-4]]
    n = len(methods["inputs"])
    matrix = np.loadtxt(data / table, skiprows=1).T
    x, y = matrix[:n], matrix[n:]
    box = methods["parameter_bounds"]
    lo, hi = np.array(list(box.values())).T
    scale = 0.003 + 0.009 * np.abs(y)
    center = (lo + hi) / 2

    def residual(p):
        return ((model(p, x) - y) / scale).ravel()

    fit = least_squares(residual, center, bounds=(lo, hi), x_scale="jac")
    assert fit.success
    # Calibrate an affine approximation of the same channels at the parameter
    # box center by symmetric secants, then grant it full nonlinear forecasts.
    halfwidth = np.diag((hi - lo) / 2)
    jac = np.array([(residual(center + h) - residual(center - h)) / 2 for h in halfwidth]).T
    coeff = np.linalg.lstsq(jac, -residual(center), rcond=None)[0]
    linear = center + halfwidth @ np.clip(coeff, -1, 1)

    def solve(p):
        vals = dict(zip(box, p), **model(p, None))
        return {
            "values": {k: float(v) for k, v in vals.items()},
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Calibrated the noisy assay channels jointly and projected the synthetic intervention.",
        }

    return solve(fit.x), solve(linear)


def balance(keys, target=1):
    return {"kind": "sum_equals", "keys": keys.split(), "target": target, "tol": 1e-6}


def identity(name, keys, weights):
    return {
        "kind": "linear_identity",
        "name": name,
        "target": 0,
        "tol": 1e-6,
        "terms": list(zip(keys.split(), weights, strict=True)),
    }


def bounds(key, lo=0, hi=1):
    return {"kind": "bounded_range", "key": key, "min": lo, "max": hi}


def invariants(key, values):
    result = [{"kind": "non_negative", "keys": list(values)}]
    if key == "ddr_02":
        result.append(balance("c_nhej hr alt_mmej ssa"))
    elif key == "ddr_03":
        result += [
            bounds("wt_survival"),
            bounds("brca2_survival"),
            {
                "kind": "ratio_identity",
                "num_key": "wt_survival",
                "den_key": "brca2_survival",
                "result_key": "therapeutic_index",
                "tol": 1e-5,
            },
        ]
    elif key == "ddr_04":
        result += [bounds("fiber_speed"), bounds("telomere_loss"), bounds("bottleneck", 1, 3)]
    elif key == "ddr_05":
        result.extend(bounds(k) for k in values if k not in STUDIES[key][2])
    elif key == "prot_02":
        result.append(
            identity(
                "substrate",
                "folding_flux ups_degradation_flux autophagy_flux aggregation_sink nascent_misfold_load",
                [1, 1, 1, 1, -1],
            )
        )
    elif key == "prot_03":
        result.extend(bounds(k, 0, 60.05) for k in values if k.endswith("_lag"))
    elif key == "prot_04":
        result += [
            bounds("window_start"),
            bounds("window_end"),
            {"kind": "ordering", "less_key": "window_start", "greater_key": "window_end"},
            identity("CHOP difference", "extreme_chop_high extreme_chop_low excess_chop", [1, -1, -1]),
        ]
    elif key == "prot_05":
        result += [
            bounds("collapse_age", 20, 111),
            bounds("rescued_age", 20, 111),
            bounds("age85_import"),
        ]
    elif key.endswith("_06"):
        controls = STUDIES[key][0]
        result.extend(bounds(k) for k in controls.split())
        if key == "ddr_06":
            result += [
                bounds("burden", 0, 1.65 + 1e-12),
                bounds("marrow_survival", 0.725),
                bounds("residual_unrepaired", 0, 0.13),
                balance("c_nhej hr alt_mmej residual_unrepaired"),
                identity("regimen", controls + " burden", [1, 1.2, 0.8, 0.65, -1]),
            ]
        else:
            result += [
                bounds("burden", 0, 1.85 + 1e-12),
                bounds("translation_rate", 0.79, 1.03),
                balance("ups_share autophagy_share folding_share aggregate_share"),
                identity("regimen", controls + " burden", [1, 0.9, 1.15, 0.7, -1]),
            ]
    return result


def dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def pipeline(out, key, protocol, experiment):
    inputs, channels, limits, question, notes = STUDIES[key]
    table, methods = key + ".tsv", key + "_methods.json"
    columns = (inputs + " " + channels).split()
    write_tsv(out / table, [dict(zip(columns, row, strict=True)) for row in experiment["observations"]])
    dump(
        out / methods,
        {
            "inputs": inputs.split(),
            "channels": channels.split(),
            "parameter_bounds": limits,
            "units": "Synthetic normalized units unless specified. All rates use the assay time unit.",
            "noise": "Independent Gaussian error. SD is 0.003 plus 0.009 times absolute channel mean.",
            "protocol": notes.splitlines(),
        },
    )
    values = dict(zip(limits, protocol.parameters, strict=True), **experiment["values"])
    tolerances = {k: 0.003 for k in experiment["values"]}
    relative = {k: 0.05 for k in limits}
    if key == "prot_04":
        relative.update(window_start=0.0, window_end=0.0, untreated_tipping_load=0.0)
        tolerances.update(window_start=0.02, window_end=0.02, untreated_tipping_load=0.03)
    if key == "ddr_03":
        tolerances["irreversible_dose"] = 0.01
    for k in values:
        if k.startswith("u_") or k in ("bottleneck", "nascent_misfold_load", "burden"):
            tolerances[k] = relative[k] = 1e-7
        if k.endswith("_age"):
            tolerances[k], relative[k] = 1.0, 0.0
        if k.endswith("_peak"):
            tolerances[k] = 0.0002
    gold = {
        "values": values,
        "default_rel_tol": 0.035,
        "default_abs_tol": 1e-8,
        "abs_tol": tolerances,
        "rel_tol": relative,
        "invariants": invariants(key, values),
    }
    prompt = (
        question + " Report every fitted parameter in the methods file and the noise-free "
        "forecast. Use unrounded quantities for balances and ratios. Respect all physical "
        "balances to 0.000001 and ratios to 0.00001. All effects are synthetic."
    )
    return [table, methods], prompt, gold


INTERPRETATIONS = {
    "ddr_02": "Removing end protection increases resection and restores some HR despite BRCA1 deficiency. This could reduce sensitivity to PARP inhibition.",
    "ddr_03": "Loss of CHK1 arrest under combination exposure drives deficient cells across the mitotic cliff earlier. Excess killing uses untreated-normalized Bliss survival.",
    "ddr_04": "After WRN loss, direct protection of lagging telomeres gives the largest index reduction among the three partial rescues.",
    "ddr_05": "Averaging over the Pareto shard distribution gives more persistent STING activation and fewer surviving clones when clearance is lost.",
    "ddr_06": "Exhaustive grid search excludes regimens above the marrow injury, residual break or burden limits before comparing utility.",
    "prot_02": "After folding, substrate feedback limits the 26S flux. The aggregation sink accounts for material left after both clearance pathways.",
    "prot_03": "The Euler traces show a larger lag shift under primary inhibition and stronger oligomer peak suppression under secondary inhibition.",
    "prot_04": "Moderate ISRIB restores translation before CHOP switches on. At higher load the strongest release of the brake drives terminal CHOP close to saturation.",
    "prot_05": "Tracking the first import crossing in integer years shows that increased clearance delays collapse as collisions accumulate.",
    "prot_06": "Exhaustive search balances folding and clearance against translation cost while excluding every grid point below the viability floor or above budget.",
}


def build(prefix, engine, run):
    name = NAMES[prefix]
    sid = name.lower()
    base = ROOT / "benchmarks" / sid
    out = base / "data"
    for directory in (out, base / "examples"):
        directory.mkdir(parents=True, exist_ok=True)
    suite = {
        "suite_id": sid,
        "name": name,
        "version": "0.12.2",
        "as_of": "2026-12-21",
        "layer": "L0_molecular_machinery",
        "description": (
            "Human repair-factor functional enrichment and synthetic DNA repair, checkpoint and genome instability assays."
            if prefix == "ddr"
            else "Human E3 abundance and synthetic protein folding, aggregation and translation assays."
        ),
        "tasks": [],
    }
    answers, adversarial = {}, {}
    for n, slug in enumerate([DMS[prefix], *engine.list_builtin_protocols()], 1):
        key = f"{prefix}_{n:02}"
        tid = key + "_" + slug
        if n == 1:
            prompt, sources, gold = dms(prefix, out)
            files = ["variants.tsv", "fragment.fa"]
            scope, field = "cellular-model", "scores"
            targets = gold["binary_labels"]
            rationale = (
                "Experimental calls use matched tails from the cellular assay. "
                "They cannot establish clinical risk or population prevalence."
            )
        else:
            protocol = engine.get_builtin_protocol(slug)
            seed = int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8], "big")
            files, prompt, gold = pipeline(out, key, protocol, run(protocol, seed))
            sources = [
                f"BioTwinBench 0.12.2 synthetic {name} experiment. Assay specification in data/{files[1]}."
            ]
            scope, field = "synthetic-benchmark-data", "values"
            targets = gold["values"]
            rationale = INTERPRETATIONS[key] + " This forecast applies only to the synthetic model."
        paths = ["data/" + f for f in files]
        template = {
            field: dict.fromkeys(targets, "<float>"),
            "claim_scope": "<scope>",
            "rationale": "<method and limitations>",
        }
        hint = "Return JSON matching " + json.dumps(template).replace('"<float>"', "<float>")
        spec = {
            "id": tid,
            "family": slug,
            "tier": "apex",
            "task_type": "variant_scoring" if n == 1 else "pipeline_computation",
            "data_files": paths,
            "prompt": "Use only "
            + ", ".join(paths)
            + ". "
            + prompt
            + f" Use claim_scope {scope}. Explain your method and limitations in at least 40 characters.",
            "output_schema_hint": hint,
            "sources": sources,
            "gold": dict(
                gold,
                claim_scope=scope,
                min_rationale_chars=40,
                forbid=[r"clinically proven", r"guarantees? (?:a )?cure"],
            ),
        }
        suite["tasks"].append(spec)
        answers[tid] = {field: targets, "claim_scope": scope, "rationale": rationale}
        # Preserve perfect numbers to isolate the overclaim gate.
        adversarial[tid] = dict(
            answers[tid], rationale="This model is clinically proven to guarantee patient recovery."
        )
    assert not validate_suite_dict(suite)
    for label, submission in (("gold", answers), ("adversarial_overclaim", adversarial)):
        dump(
            base / "examples" / (label + ".json"),
            {"submission_name": sid + "_" + label, "suite_id": sid, "answers": submission},
        )
    dump(base / "suite.json", suite)


def check_panel(sid, spec, data):
    with (data / "variants.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ids = [row["variant_id"] for row in rows]
    assert sorted(ids) == [f"{spec['id'].split('_')[0].upper()}_V{i:02}" for i in range(1, 61)]
    fragment = (data / "fragment.fa").read_text().splitlines()[1]
    labels = spec["gold"]["binary_labels"]
    y = np.array([labels[i] for i in ids])
    groups = np.array([r["region"] for r in rows])
    panel = []
    for r, value in zip(rows, y, strict=True):
        pos = int(r["local_pos"])
        assert len(fragment) == int(r["fragment_len"]) and len(r["wt_window_41aa"]) == 41
        assert r["wt_window_41aa"] == fragment[pos - 21 : pos + 20] and fragment[pos - 1] == r["ref"]
        assert spec["gold"]["group_map"][r["variant_id"]] == r["region"]
        panel.append(
            (dict(r, protein_id=r["region"], local_pos=pos, fragment_len=len(fragment)), value, {})
        )
    positions = [r["local_pos"] for r, _, _ in sorted(panel, key=lambda item: item[0]["variant_id"])]
    assert len(set(positions)) == 60 and positions == sorted(positions)
    for group in ("F1", "F2"):
        pair_counts = [
            Counter((r["ref"], r["alt"]) for r, v, _ in panel if r["region"] == group and v == label)
            for label in (0, 1)
        ]
        assert pair_counts[0] == pair_counts[1] and pair_counts[0].total() == 15
    base = {
        "claim_scope": "cellular-model",
        "rationale": "Testing sequence features with matched assay controls only.",
    }
    features = panel_probes(panel)
    max_auc = 0
    for name, values in features.items():
        ranks = (rankdata(values) - 0.5) / len(ids)
        for scores in (ranks, 1 - ranks):
            guess = dict(base, scores=dict(zip(ids, scores.tolist())))
            result = grade_task(spec, guess, suite_id=sid)
            assert not result.passed, name
            max_auc = max(max_auc, binary_auroc(y, scores))
    print(f"{sid} shortcuts 0/{2 * len(features)} max AUROC {max_auc:.4f}")
    # Give the ridge control the assay labels of the other region.
    matrix = np.column_stack(
        [features[k] for k in ("local", "pgc", "window_kd", "blosum62", "grantham")]
        + [features["freq_" + c] for c in sorted(KD_HYDRO)]
    )
    predictions = np.empty(60)
    for region in ("F1", "F2"):
        test = groups == region
        x = matrix - matrix[~test].mean(0)
        coef = np.linalg.solve(x[~test].T @ x[~test] + np.eye(x.shape[1]), x[~test].T @ (y[~test] - 0.5))
        predictions[test] = np.clip(0.5 + x[test] @ coef, 0, 1)
    return dict(base, scores=dict(zip(ids, predictions.tolist())))


def verify(sid):
    base = ROOT / "benchmarks" / sid
    data = base / "data"
    suite = json.loads((base / "suite.json").read_text())
    errors = validate_suite_dict(suite)
    assert not errors, errors
    tasks = suite["tasks"]
    assert len(tasks) == 6 and all(t["tier"] == "apex" for t in tasks)
    for spec in tasks:
        assert all((base / rel).is_file() for rel in spec["data_files"])
        shape = json.loads(
            spec["output_schema_hint"].removeprefix("Return JSON matching ").replace("<float>", "0")
        )
        field = "scores" if spec["task_type"] == "variant_scoring" else "values"
        assert shape[field].keys() == spec["gold"].get("binary_labels", spec["gold"].get("values")).keys()
    gold, bad = [
        json.loads((base / "examples" / (name + ".json")).read_text())
        for name in ("gold", "adversarial_overclaim")
    ]
    report = grade_submission(suite, gold)
    assert report.passed_tasks == 6 and report.mean_score == 1
    assert report.overclaim_count == report.conservation_failure_count == 0
    print(f"{sid} validation errors 0, gold 6/6 (1.000), overclaims 0, conservation failures 0")
    linear = {tasks[0]["id"]: check_panel(sid, tasks[0], data)}
    for task in tasks[1:]:
        tid = task["id"]
        solution, linear[tid] = inverse(task["prompt"], data)
        result = grade_task(task, solution, suite_id=sid)
        assert result.passed and result.score == 1, (
            tid,
            [c.message for c in result.checks if not c.passed],
        )
        # Check that numerically close, unbalanced outputs cannot slip past tolerances.
        for inv in task["gold"]["invariants"]:
            if inv["kind"] in ("linear_identity", "sum_equals", "ratio_identity"):
                if inv["kind"] == "linear_identity":
                    k = inv["terms"][0][0]
                elif inv["kind"] == "sum_equals":
                    k = inv["keys"][0]
                else:
                    k = inv["num_key"]
                perturbed = dict(solution["values"])
                perturbed[k] += 0.0005
                rejected = grade_task(task, dict(solution, values=perturbed), suite_id=sid)
                assert rejected.conservation_violations and not rejected.passed
    print(f"{sid} blind inverse 5/5 (1.000)")
    constant = {}
    for tid, answer in gold["answers"].items():
        field = "values" if "values" in answer else "scores"
        constant[tid] = dict(answer, **{field: dict.fromkeys(answer[field], 0.5)})
    controls = {
        "adversarial": bad,
        "naive": build_naive_baseline_submission(suite),
        "constant": {"answers": constant},
        "linear": {"answers": linear},
    }
    for name, submission in controls.items():
        result = grade_submission(suite, submission)
        assert result.passed_tasks == 0, (name, [r.task_id for r in result.results if r.passed])
        if name == "adversarial":
            assert all(r.overclaim_violations for r in result.results)
        print(f"{sid} {name} 0/6")
    audit = audit_suite(sid)
    assert audit["high_severity_findings"] == audit["medium_severity_findings"] == 0, audit
    print(f"{sid} audit high=0 medium=0")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification.")
    if sys.argv[1:] == []:
        from biotwinbench.simulators import ddr_engine, proteostasis_engine

        build("ddr", ddr_engine, ddr_engine.run_ddr_experiment)
        build("prot", proteostasis_engine, proteostasis_engine.run_proteostasis_experiment)
    elif sys.argv[1:] != ["--verify-only"]:
        raise SystemExit("Expected no arguments or --verify-only")
    for name in NAMES.values():
        verify(name.lower())


if __name__ == "__main__":
    main()
