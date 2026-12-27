"""Build a small, deterministic research bundle from an explicit file inventory."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
LINEAGE = """PLAN.md BOUNDARY.md README.md sources.py extract.R evaluate.py results.json boundary.py boundary.json demo.py layout.html demo.html"""
SURVIVAL = """trees.py trees.json PLAN.md REPLICATION.md README.md sources.py evaluate.py replicate.py results.json later.json demo.py layout.html demo.html"""
COURSE = """ASSAY.md assay_results.md assay.py assay.json calibration.py calibration.html assay_layout.html PLAN.md COURSE.md RISK.md TRANSFER.md transfer.py transfer.json README.md evaluate.py course.py risk.py sources.py results.json course.json risk.json demo.py demo.html layout.html"""
INFANCY = """PLAN.md PATH.md SMOOTH.md README.md evaluate.py sources.py results.json path.py path.json smoothing.py smoothing.json demo.py demo.html layout.html"""
PAIRED = """PLAN.md STATE.md TRANSFER.md README.md evaluate.py sources.py results.json state.py state.json transfer.py transfer.json trees.py trees.json demo.py demo.html layout.html"""
COLONY = """PLAN.md MIXTURE.md README.md evaluate.py sources.py results.json mixture.py mixture.json demo.py demo.html layout.html"""
GRAFT = """CONTRACTION.md contraction.py contraction.json PLAN.md README.md BOUNDS.md evaluate.py sources.py early.py early.json bounds.py bounds.json ages.py ages.json results.json demo.py demo.html layout.html"""
RECOVERY = """PLAN.md OVERHANG.md STABILITY.md CALIBRATION.md README.md evaluate.py overhang.py stability.py calibration.py noise.py noise.json calibration.json results.json overhang.json stability.json demo.py demo.html layout.html"""
FAMILY = """TRIOS.md ROBUST.md trio_results.md trios.py trios.json families.py family_layout.html families.html RANK.md WEIGHT.md order_results.md orders.py orders.json weights.py weights.json rank_sources.py order_layout.html explorer.py explorer.html PLAN.md SPECIFICITY.md TRANSFER.md README.md sources.py refit.py evaluate.py results.json transfer.py transfer.json specificity.py specificity.json demo.py demo.html layout.html"""
BIRTH = """PLAN.md EXTENSION.md README.md demo.html demo.py layout.html evaluate.py results.json subsets.py"""
LONG = """ADULTS.md PLAN.md README.md REFIT.md adults.json adults.py demo.html demo.py evaluate.py layout.html refit.json refit.py results.json wash.py"""
TISSUES = """COLONIES.md INTERNAL.md PLAN.md README.md TRANSFER.md adaptive.json adaptive.py colonies.json colonies.py demo.html demo.py evaluate.py internal.json internal.py lymphocytes.json lymphocytes.py moments.json moments.py results.json sources.py template.html transfer.json transfer.py"""
SERIAL = """PLAN.md REGION.md README.md sources.py evaluate.py results.json sensitivity.py sensitivity.json region.py region.json tables.py tables.json crosscheck.py demo.py layout.html demo.html"""
RATES = """TIME.md timecourse.py timecourse.json PLAN.md STRESS.md PAIR.md sources.py evaluate.py audit.py stress.py pairs.py results.json audit.json stress.json pairs.json README.md demo.py demo.html"""
MISSION = """PLAN.md HISTORY.md MATCH.md README.md sources.py evaluate.py history.py match.py audit.py demo.py demo.html results.json history.json match.json"""
REGIONS = """PLAN.md RESERVE.md CALIBRATION.md CONTAINERS.md CROSSFIT.md SUBSETS.md ORDER.md README.md evaluate.py results.json reserve.py reserve.json containers.py containers.json crossfit.py crossfit.json strata.py order.py order.json audit.py demo.py demo.html"""
TRACKING = """BATCH.md SPLIT.md SWAP.md FINDINGS.md batch.py batch.json split.py split.json swap.py swap.json audit.py identity.py identity.html PLAN.md STRESS.md PRECISION.md TUNING.md README.md sources.py evaluate.py results.json stress.py stress.json precision.py precision.json tuning.py tuning.json demo.py demo.html"""
ENDMAP = """FINDINGS.md TAIL.md ORIGIN.md IMAGING.md crossing.py crossing.html imaging.py imaging.json bridge.py bridge.json tail.py tail.json origin.py origin.json replicate.py map.json verify.py EXTERNAL.md PLAN.md TRANSFER.md PAIRED.md DEPTH.md README.md sources.py evaluate.py results.json transfer.py transfer.json paired.py paired.json depth.py depth.json robust.py robust.json demo.py layout.html demo.html"""
INCIDENCE = """PLAN.md EXTENSION.md ORGANS.md HOSPITALS.md README.md sources.py evaluate.py results.json extension.py extension.json organs.py organs.json hospitals.py hospitals.json stress.py stress.json layout.html demo.py demo.html"""
POPULATIONS = """PLAN.md ERRATUM.md STRESS.md README.md evaluate.py results.json stress.py stress.json layout.html demo.py demo.html"""
GLYCEMIA = """PLAN.md PERTURB.md DONOR_AUDIT.md SURVEY.md HISTORY.md README.md evaluate.py sources.py results.json perturb.py perturb.json donation.py audit.py audit.json history.py history.json survey.py survey.json survey_sources.txt layout.html demo.py demo.html"""
METABOLISM = """PLAN.md CARRY.md ARCHIVE.md PAIRED.md DRIFT.md README.md sources.py stanford.py evaluate.py results.json carry.py carry.json archive.py archive.json paired.py paired.json drift.py drift.json offline.py demo.py demo.html layout.html"""
TOP = """biotwinbench/simulators/telomere_incidence.py tests/test_telo_incidence.py biotwinbench/simulators/telomere_population.py tests/test_telo_population.py biotwinbench/simulators/telomere_glycemia.py tests/test_telo_glycemia.py biotwinbench/simulators/telomere_metabolism.py tests/test_telo_metabolism.py scripts/build_linked_sources.py scripts/build_v3_physical.py scripts/build_v3_vitals.py scripts/build_v2_ipop.py biotwinbench/challenge/transfer_engine.py evals/transfer_v3/moments.json evals/transfer_v3/results.json evals/transfer_v3/submissions/astra.json evals/transfer_v3/submissions/neon.json evals/transfer_v3/submissions/carbon.json evals/transfer_v3/submissions/fable.json evals/transfer_v3/submissions/opus.json evals/transfer_v3/submissions/grok.json tests/test_telo_age_map.py biotwinbench/simulators/telomere_age_map.py tests/test_telo_visits.py biotwinbench/simulators/telomere_visits.py tests/test_telo_regions.py biotwinbench/simulators/telomere_regions.py tests/test_telo_tracking.py biotwinbench/simulators/telomere_tracking.py tests/test_telo_tail.py biotwinbench/simulators/telomere_tail.py tests/test_telo_endmap.py biotwinbench/simulators/telomere_endmap.py tests/test_telo_serial.py biotwinbench/simulators/telomere_serial.py tests/test_telo_trios.py tests/test_telo_order.py biotwinbench/simulators/telomere_order.py LICENSE tests/test_telo_lineage.py biotwinbench/simulators/telomere_lineage.py tests/test_telo_survival.py biotwinbench/simulators/telomere_survival.py tests/test_telo_assay.py tests/test_telo_course.py biotwinbench/simulators/telomere_course.py tests/test_telo_infancy.py biotwinbench/simulators/telomere_infancy.py tests/test_telo_paired.py biotwinbench/simulators/telomere_paired.py tests/test_telo_colony.py biotwinbench/simulators/telomere_colony.py tests/test_telo_graft.py biotwinbench/simulators/telomere_graft.py tests/test_telo_recovery.py biotwinbench/simulators/telomere_recovery.py tests/test_telo_inheritance.py biotwinbench/simulators/telomere_inheritance.py tests/test_telo_birth.py biotwinbench/simulators/telomere_birth.py evals/transfer_v3/packet.json tests/test_telo_followup.py tests/test_tissue_telomeres.py biotwinbench/simulators/tissue_telomeres.py biotwinbench/simulators/telomere_followup.py"""
START = """# BioTwinBench · TeloBench research replay

Start with the twenty-seven offline explorers. No server or account is needed.

* [Do telomere patterns travel?](studies/telomere/incidence/demo.html) · [Four biobanks and a failed cancer test](studies/telomere/incidence/README.md)
* [Do the same cancers stand out?](studies/telomere/populations/demo.html) · [Population associations, uncertainty and transfer failures](studies/telomere/populations/README.md)
* [Eight weeks after a blood donation](studies/telomere/glycemia/demo.html) · [Red cell turnover, blood sugar and telomeres](studies/telomere/glycemia/README.md)
* [Can a forecast win by standing still?](studies/telomere/metabolism/demo.html) · [Paired comparisons and blood panels](studies/telomere/metabolism/README.md)
* [Which ends vary most with age?](studies/telomere/age_map/demo.html) · [Cross-study prediction and workbook audit](studies/telomere/age_map/README.md)
* [Whose signal helps?](studies/telomere/mission/demo.html) · [Genomic and cell-free forecasts](studies/telomere/mission/README.md)
* [Does the order carry over?](studies/telomere/regions/demo.html) · [Paired controls and the optional FGDS replay](studies/telomere/regions/README.md)
* [The wrong sample test](studies/telomere/tracking/identity.html) · [Assay group controls and optional replay](studies/telomere/tracking/FINDINGS.md)
* [When two people change the answer](studies/telomere/tracking/demo.html) · [Age forecasts and a cross-tissue stress test](studies/telomere/tracking/README.md)
* [Which end runs short?](studies/telomere/endmap/crossing.html) · [Imaging refits and the low end of a distribution](studies/telomere/endmap/FINDINGS.md)
* [Where the telomere map breaks](studies/telomere/endmap/demo.html) · [Chromosome-end transfer and the matched read audit](studies/telomere/endmap/README.md) · [Independent check without dependencies](studies/telomere/endmap/EXTERNAL.md)
* [Which links help?](studies/telomere/serial/demo.html) · [Refit an eight-measurement model from aggregate tables](studies/telomere/serial/README.md)
* [Why three families matter](studies/telomere/inheritance/families.html) · [Read the transfer test](studies/telomere/inheritance/trio_results.md)
* [Where inheritance breaks down](studies/telomere/inheritance/explorer.html) · [Methods and sources](studies/telomere/inheritance/order_results.md)
* [What did the cell family tree know?](studies/telomere/lineage/demo.html) · [Methods and sources](studies/telomere/lineage/README.md)
* [What did the blood tests add?](studies/telomere/survival/demo.html) · [Methods and sources](studies/telomere/survival/README.md)
* [Rescale the same blood readings](studies/telomere/course/calibration.html) · [Incomplete follow-up and uncertainty](studies/telomere/course/assay_results.md)
* [Same blood measurement, different forecasts](studies/telomere/course/demo.html) · [Methods and outcomes](studies/telomere/course/README.md)
* [What a one-year forecast misses](studies/telomere/infancy/demo.html) · [Methods and timing checks](studies/telomere/infancy/README.md)
* [Does the signal follow the sample?](studies/telomere/paired/demo.html) · [Methods and optional tree check](studies/telomere/paired/README.md)
* [The blood colony comparison](studies/telomere/colonylink/demo.html) · [Methods](studies/telomere/colonylink/README.md)
* [The donor test](studies/telomere/graft/demo.html) · [Methods](studies/telomere/graft/README.md) · [Adjusting for the starting value](studies/telomere/graft/CONTRACTION.md) · [Plot bounds](studies/telomere/graft/BOUNDS.md)
* [Liver recovery and paired assays](studies/telomere/recovery/demo.html) · [Methods and original sources](studies/telomere/recovery/README.md)
* [Telomere inheritance](studies/telomere/inheritance/demo.html) · [Methods and original sources](studies/telomere/inheritance/README.md)
* [From birth to age four](studies/telomere/birth/demo.html) · [Methods and original sources](studies/telomere/birth/README.md)
* [Predict the next visit](studies/telomere/longitudinal/demo.html) · [Methods and original sources](studies/telomere/longitudinal/README.md)
* [Predict a hidden tissue](studies/telomere/tissues/demo.html) · [Methods and original sources](studies/telomere/tissues/README.md)

This subset contains aggregate results, twenty-four simulator modules, the aggregate transfer archive and six submitted programs and the analysis code. It does not ship participant files, fitted individual predictions or a complete BioTwinBench checkout. The Python package initializers here are empty to isolate this subset. Use the installation commands below in place of the editable installation in the project notes.

## Forecast audit

Open the first explorer directly. Use NumPy and openpyxl with Python 3.11 or later. Run `python replay.py --incidence-only --download` once to fetch four public inputs and check the results. Run `python replay.py --incidence-only` to repeat offline. See the methods for limitations and independent checks.

For the second explorer, reproduce its comparisons from three public research articles with NumPy and `python replay.py --populations-only --download`. Use `python replay.py --populations-only` for later offline checks. This study tests published association estimates across cancer types. It cannot estimate personal risk or establish intervention safety.

To check the third explorer’s Dutch donor analysis, install NumPy and openpyxl and run `python replay.py --donation-only --download`. This fetches one workbook and checks the fixed forecasts, independent calculation, exact assignments and early histories. The separate `--glycemia-only --download` option checks the entire extension including the US survey (80 inputs with full dependencies). The 72 survey files are optional in the default run.

For the static forecast audit, open the fourth explorer. With Python 3.11 or later and NumPy, run `python replay.py --scores-only` offline to recompute the archived comparisons from aggregate matrices. Intervals in the explorer are saved results.

After installing the full dependencies below, `python replay.py --metabolism-only --download` checks the telomere and lipid analyses from four pinned sources. An optional deeper check, `python replay.py --participant-check --download`, reproduces the forecast audit with 10,000 paired resamples from public records, including 2,000 hospital files. Use a private directory and drop `--download` after the first run. The participant check is separate from the default replay.

## Quick replay for the chromosome age comparison

Using the Python environment below, run `python replay.py --age-only --download`. The analysis fetches seven public sources with pinned checksums. Keep these inputs local. Use `python replay.py --age-only` to repeat offline.

## Quick replay for short forecasts

With Python 3.11 or newer and NumPy, run `python replay.py --mission-only --download`. This retrieves a single table from the public AMADEE-24 archive. Keep source data private. Omit the download flag for an offline rerun.

## Quick replay for the two-tissue comparison

In a fresh Python environment, these two commands check the archive and rerun the comparison from three checksum-pinned public files. Keep the inputs local under the source studies’ terms. Drop the download option for an offline rerun. The demo also opens without Python.

```sh
python -m pip install 'numpy>=1.26' 'pandas>=2.2' 'pyreadstat==1.3.9'
python replay.py --regions-only --download
```

## Full replay

Extract the ZIP. From this folder, using Python 3.11 or newer in a fresh virtual environment, run the following commands. We verified the analyses with Python 3.14, NumPy 2.5.4, pandas 3.1.2, openpyxl 3.1.5, pypdf 7.4.2 Pillow 13.0.0 and xlrd 2.0.2.

```sh
python -m pip install 'numpy>=1.26' 'pandas>=2.2' 'pypdf==7.4.2' 'openpyxl==3.1.5' 'Pillow==13.0.0' 'xlrd==2.0.2'
python -m unittest tests.test_telo_incidence tests.test_telo_population tests.test_telo_glycemia tests.test_telo_metabolism tests.test_telo_age_map tests.test_telo_visits tests.test_telo_regions tests.test_telo_tracking tests.test_telo_tail tests.test_telo_endmap tests.test_telo_serial tests.test_telo_trios tests.test_telo_order tests.test_telo_lineage tests.test_telo_survival tests.test_telo_assay tests.test_telo_course tests.test_telo_infancy tests.test_telo_paired tests.test_telo_colony tests.test_telo_graft tests.test_telo_recovery tests.test_telo_inheritance tests.test_telo_birth tests.test_telo_followup tests.test_tissue_telomeres
python replay.py --download
```

The first default replay fetches 98 checksum-pinned public research inputs, including one assay table and two spreadsheets fetched by HTTP range. Keep them local, especially the additional sensitive fields in the Bangladesh file. Use the sources under their own terms. Subsequent replays with the same data need only `python replay.py`. Pass `--directory PATH` to set a different private data directory. The separate cell lineage replay needs base R on PATH. Run `python replay.py --lineage-only --download` to fetch 12 pinned files, including two already used in the default replay. Drop the download flag on subsequent runs. The [optional wrong sample test](studies/telomere/tracking/FINDINGS.md) adds one public file and needs pyreadstat. The optional paired and survival tree checks run separately as described in those studies. No API credentials or AI calls are needed. This archive is for retrospective research. No competition scores are updated.
"""

REPLAY = '''"""Replay every included study from pinned inputs and compare to its archive."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=Path.home()/".cache"/"biotwinbench"/"telo-replay")
    p.add_argument("--download",action="store_true")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--donation-only",action="store_true",help="Check the Dutch predictions from a single pinned workbook")
    group.add_argument("--glycemia-only",action="store_true",help="Run all blood sugar and donation tests including the US survey")
    group.add_argument("--incidence-only",action="store_true",help="Check disease associations across four biobanks")
    group.add_argument("--populations-only",action="store_true",help="Check association profiles from three research articles")
    group.add_argument("--scores-only",action="store_true",help="Offline verification of aggregate forecast scores")
    group.add_argument("--metabolism-only",action="store_true",help="Cross-cohort telomere, lipid and pressure checks")
    group.add_argument("--participant-check",action="store_true",help="Optional participant-level replay of the longitudinal audit")
    group.add_argument("--age-only",action="store_true",help="Check the age slopes, source audit and imaging comparisons")
    group.add_argument("--mission-only",action="store_true",help="Check one-step forecasts using NumPy and one public CSV")
    group.add_argument("--regions-only",action="store_true",help="Check both paired tissue studies with NumPy, pandas and pyreadstat")
    group.add_argument("--lineage-only",action="store_true",help="Run the cell lineage study separately with base R")
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    for entry in (root/"SHA256SUMS").read_text().splitlines():
        digest,rel=entry.split("  ",1)
        if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=digest:
            raise SystemExit("Changed file "+rel)
    os.umask(0o077)
    os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    standard=[("incidence","evaluate extension organs hospitals stress demo"),("populations","evaluate stress demo"),("glycemia","evaluate perturb audit history demo"),("metabolism","evaluate carry offline demo"),("age_map","evaluate audit stress pairs timecourse demo"),("mission","evaluate history match audit demo"),("regions","evaluate reserve crossfit audit demo"),("tracking","evaluate stress precision tuning demo"),("endmap","evaluate transfer paired depth robust verify demo imaging bridge tail origin crossing"),("serial","evaluate sensitivity region tables crosscheck demo"),("survival","evaluate replicate demo"),("course","evaluate course risk transfer assay calibration demo"),("infancy","evaluate path smoothing demo"),("paired","evaluate state transfer demo"),("colonylink","evaluate mixture demo"),("graft","early evaluate bounds ages contraction demo"),("recovery","evaluate calibration overhang stability noise demo"),("longitudinal","evaluate adults refit demo"),("tissues","evaluate internal transfer adaptive colonies moments lymphocytes demo"),("birth","evaluate demo"),("inheritance","evaluate transfer specificity demo orders weights explorer trios families")]
    if args.incidence_only:
        standard=[("incidence","evaluate extension organs hospitals stress demo")]
    elif args.populations_only:
        standard=[("populations","evaluate stress demo")]
    elif args.donation_only:
        standard=[("glycemia","donation audit history demo")]
    elif args.glycemia_only:
        standard=[("glycemia","evaluate perturb audit history survey demo")]
    elif args.scores_only:
        standard=[("metabolism","offline demo")]
    elif args.metabolism_only:
        standard=[("metabolism","evaluate carry offline demo")]
    elif args.participant_check:
        standard=[("metabolism","offline paired drift demo")]
    elif args.age_only:
        standard=[("age_map","evaluate audit stress pairs timecourse demo")]
    elif args.mission_only:
        standard=[("mission","evaluate history match audit demo")]
    elif args.regions_only:
        standard=[("tracking","batch"), ("regions","evaluate reserve containers crossfit audit order demo")]
    elif args.lineage_only:
        standard=[("lineage","evaluate boundary demo")]
    for group,names in standard:
        for name in names.split():
            module="studies.telomere."+group+"."+name
            cmd=[sys.executable,"-m",module,"--check"]
            if name not in ("offline","crossing","demo","explorer","families","early","noise","moments","lymphocytes") and (group,name)!=("course","calibration"):
                cmd.append(str(args.directory.expanduser().resolve()))
            if args.download and ((group in ("glycemia","populations","incidence") and name!="demo") or (group=="metabolism" and name in ("carry","paired","drift")) or (group=="age_map" and name in ("stress","timecourse")) or name in ("batch","evaluate","region","orders","trios","replicate","adults","colonies","bounds","ages") or (group in ("endmap","inheritance","paired","course") and name=="transfer") or (group=="endmap" and name in ("depth","imaging","tail","origin"))): cmd.append("--download")
            subprocess.run(cmd,cwd=root,check=True)
    print("Requested research replays matched.")

if __name__=="__main__": main()
'''


def files():
    paths = TOP.split()
    for k, list_ in (
        ("incidence", INCIDENCE),
        ("populations", POPULATIONS),
        ("glycemia", GLYCEMIA),
        ("metabolism", METABOLISM),
        ("age_map", RATES),
        ("mission", MISSION),
        ("regions", REGIONS),
        ("tracking", TRACKING),
        ("endmap", ENDMAP),
        ("serial", SERIAL),
        ("lineage", LINEAGE),
        ("survival", SURVIVAL),
        ("course", COURSE),
        ("infancy", INFANCY),
        ("paired", PAIRED),
        ("colonylink", COLONY),
        ("graft", GRAFT),
        ("recovery", RECOVERY),
        ("inheritance", FAMILY),
        ("birth", BIRTH),
        ("longitudinal", LONG),
        ("tissues", TISSUES),
    ):
        paths.extend("studies/telomere/" + k + "/" + name for name in list_.split())
    contents = {rel: (ROOT / rel).read_bytes() for rel in paths}
    for package in (
        "tests",
        "scripts",
        "biotwinbench/challenge",
        "studies/telomere/incidence",
        "studies/telomere/populations",
        "studies/telomere/glycemia",
        "studies/telomere/metabolism",
        "studies",
        "studies/telomere",
        "studies/telomere/inheritance",
        "studies/telomere/recovery",
        "studies/telomere/age_map",
        "studies/telomere/mission",
        "studies/telomere/regions",
        "studies/telomere/tracking",
        "studies/telomere/endmap",
        "studies/telomere/serial",
        "studies/telomere/lineage",
        "studies/telomere/survival",
        "studies/telomere/course",
        "studies/telomere/infancy",
        "studies/telomere/paired",
        "studies/telomere/colonylink",
        "studies/telomere/graft",
        "studies/telomere/birth",
        "studies/telomere/tissues",
        "studies/telomere/longitudinal",
        "biotwinbench",
        "biotwinbench/simulators",
    ):
        contents[package + "/__init__.py"] = b""
    contents["README.md"] = START.encode()
    contents["replay.py"] = REPLAY.encode()
    contents["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(contents.items())
    ).encode()
    return contents


def build(path):
    with ZipFile(path, "x") as out:
        for name, data in sorted(files().items()):
            out.writestr(
                ZipInfo("TeloBench-replay/" + name), data, compress_type=ZIP_DEFLATED
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
