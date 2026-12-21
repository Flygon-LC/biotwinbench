#!/usr/bin/env python3
"""Reproducible fetcher for real primary public biological datasets used by BioTwinBench v0.2.

Fetches from authoritative public endpoints with SHA-256 provenance logging:
1. UniProtKB Swiss-Prot reviewed human protein sequences + domain/active-site features
2. NCBI ClinVar high-confidence Pathogenic vs Benign missense variants (rate-limited)
3. COSMIC v3.4 GRCh38 96-channel SBS mutational signature matrix (AlexandrovLab)
4. HAGR CellAge v3 human cellular senescence gene catalog
5. HAGR AnAge vertebrate comparative longevity & allometry database
6. NCBI RefSeq NC_012920.1 complete human mitochondrial genome (rCRS)
7. NCBI GEO GSE146575 human BJ fibroblast senescence expression series matrix
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"
CACHE.mkdir(parents=True, exist_ok=True)

UNIPROT_GENES = {
    "TERT": "O14746",
    "DKC1": "O60832",
    "POT1": "Q9NUX5",
    "TINF2": "Q9BSI4",
    "RTEL1": "Q9NZ71",
    "POLE": "Q07864",
    "POLD1": "P28340",
    "POLG": "P54098",
    "DNMT3A": "Q9Y6K1",
    "LMNA": "P02545",
    "MYH7": "P12883",
    "SCN5A": "Q14524",
}

AA3_TO_AA1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
MISSENSE_RE = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\b")


def fetch_bytes(url: str, sleep_s: float = 0.0) -> tuple[bytes, str]:
    if sleep_s > 0:
        time.sleep(sleep_s)
    req = urllib.request.Request(url, headers={"User-Agent": "BioTwinBench/0.2 (Flygon-LC; open-science)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                return raw, hashlib.sha256(raw).hexdigest()
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Unreachable: {url}")


def fetch_uniprot(provenance: list[dict[str, Any]]) -> dict[str, Any]:
    out_file = CACHE / "uniprot_proteins.json"
    if out_file.exists():
        return json.loads(out_file.read_text(encoding="utf-8"))
    proteins: dict[str, Any] = {}
    for gene, acc in UNIPROT_GENES.items():
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
        raw, sha = fetch_bytes(url, sleep_s=0.15)
        data = json.loads(raw.decode("utf-8"))
        seq = data["sequence"]["value"]
        features = []
        for f in data.get("features", []):
            ftype = f.get("type", "")
            if ftype in {"Domain", "Region", "Active site", "Binding site", "Site", "Repeat", "Motif", "Transmembrane", "Zinc finger"}:
                loc = f.get("location", {})
                start = loc.get("start", {}).get("value")
                end = loc.get("end", {}).get("value")
                if isinstance(start, int) and isinstance(end, int):
                    features.append({
                        "type": ftype,
                        "start": start,
                        "end": end,
                        "description": f.get("description", ""),
                    })
        proteins[gene] = {
            "gene": gene,
            "uniprot_accession": acc,
            "protein_name": data.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", gene),
            "length": len(seq),
            "sequence": seq,
            "features": features,
        }
        provenance.append({"source": "UniProtKB", "id": acc, "gene": gene, "url": url, "sha256": sha})
    out_file.write_text(json.dumps(proteins, indent=2) + "\n", encoding="utf-8")
    return proteins


def fetch_clinvar_missense(proteins: dict[str, Any], provenance: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out_file = CACHE / "clinvar_missense.json"
    if out_file.exists():
        return json.loads(out_file.read_text(encoding="utf-8"))

    # Curated set of key genes across L0 (Telo, Pol), L1 (Epi), L4 (Cardio)
    target_genes = ["TERT", "DKC1", "POT1", "TINF2", "RTEL1", "POLE", "POLD1", "POLG", "DNMT3A", "LMNA", "MYH7", "SCN5A"]
    results: dict[str, list[dict[str, Any]]] = {}

    for gene in target_genes:
        seq = proteins[gene]["sequence"]
        gene_variants: list[dict[str, Any]] = []
        seen_hgvs: set[str] = set()

        for label_name, clinsig_query, binary_label in [
            ("pathogenic", '("pathogenic"[clinsig] OR "likely pathogenic"[clinsig])', 1),
            ("benign", '("benign"[clinsig] OR "likely benign"[clinsig])', 0),
        ]:
            term = f'{gene}[gene] AND {clinsig_query} AND "missense variant"[mol_cons] AND "single gene"[prop]'
            esearch_url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
                + urllib.parse.urlencode({"db": "clinvar", "term": term, "retmax": "60", "retmode": "json"})
            )
            raw_s, sha_s = fetch_bytes(esearch_url, sleep_s=0.45)
            sdata = json.loads(raw_s.decode("utf-8"))
            uids = sdata.get("esearchresult", {}).get("idlist", [])
            if not uids:
                continue

            esum_url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
                + urllib.parse.urlencode({"db": "clinvar", "id": ",".join(uids[:50]), "retmode": "json"})
            )
            raw_e, sha_e = fetch_bytes(esum_url, sleep_s=0.45)
            edata = json.loads(raw_e.decode("utf-8")).get("result", {})
            provenance.append({"source": "NCBI_ClinVar", "gene": gene, "class": label_name, "count_uids": len(uids), "sha256": sha_e})

            for uid in uids[:50]:
                rec = edata.get(uid)
                if not isinstance(rec, dict):
                    continue
                title = rec.get("title", "")
                gc = rec.get("germline_classification", {}) or {}
                desc = str(gc.get("description", "")).lower()
                rev = str(gc.get("review_status", "")).lower()
                # Skip conflicting or uncertain interpretations
                if "conflicting" in desc or "uncertain" in desc:
                    continue
                if binary_label == 1 and "pathogenic" not in desc:
                    continue
                if binary_label == 0 and "benign" not in desc:
                    continue
                # Require at least single-submitter criteria provided, preferring multiple submitters / expert panel
                if "no assertion" in rev:
                    continue
                m = MISSENSE_RE.search(title)
                if not m:
                    continue
                ref3, pos_s, alt3 = m.group(1), m.group(2), m.group(3)
                if ref3 not in AA3_TO_AA1 or alt3 not in AA3_TO_AA1:
                    continue
                ref1, alt1 = AA3_TO_AA1[ref3], AA3_TO_AA1[alt3]
                if ref1 == alt1:
                    continue
                pos = int(pos_s)
                # Strict canonical isoform verification against UniProt Swiss-Prot sequence!
                if pos < 1 or pos > len(seq) or seq[pos - 1] != ref1:
                    continue
                hgvs_p = f"p.{ref1}{pos}{alt1}"
                if hgvs_p in seen_hgvs:
                    continue
                seen_hgvs.add(hgvs_p)
                stars = 3 if "expert panel" in rev else (2 if "multiple submitters" in rev else 1)
                gene_variants.append({
                    "clinvar_uid": uid,
                    "accession": rec.get("accession", ""),
                    "gene": gene,
                    "hgvs_p": hgvs_p,
                    "pos": pos,
                    "ref": ref1,
                    "alt": alt1,
                    "clinical_significance": gc.get("description", ""),
                    "review_status": gc.get("review_status", ""),
                    "review_stars": stars,
                    "label": binary_label,
                    "title": title,
                })

        # Sort by review stars desc, then pos asc
        gene_variants.sort(key=lambda x: (-x["review_stars"], x["pos"]))
        results[gene] = gene_variants
        print(f"ClinVar verified {gene:7s}: path={sum(v['label']==1 for v in gene_variants):2d}, ben={sum(v['label']==0 for v in gene_variants):2d}")

    out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def fetch_other_datasets(provenance: list[dict[str, Any]]) -> None:
    # 1. COSMIC v3.4 SBS GRCh38
    cosmic_path = CACHE / "COSMIC_v3.4_SBS_GRCh38.txt"
    if not cosmic_path.exists():
        url = "https://raw.githubusercontent.com/AlexandrovLab/SigProfilerAssignment/main/SigProfilerAssignment/data/Reference_Signatures/GRCh38/COSMIC_v3.4_SBS_GRCh38.txt"
        raw, sha = fetch_bytes(url)
        cosmic_path.write_bytes(raw)
        provenance.append({"source": "COSMIC_v3.4_SBS_GRCh38", "url": url, "sha256": sha})

    # 2. HAGR CellAge v3
    cellage_path = CACHE / "cellage3.tsv"
    if not cellage_path.exists():
        url = "https://genomics.senescence.info/cells/cellAge.zip"
        raw, sha = fetch_bytes(url)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            cellage_path.write_bytes(zf.read(zf.namelist()[0]))
        provenance.append({"source": "HAGR_CellAge_v3", "url": url, "sha256": sha})

    # 3. HAGR AnAge
    anage_path = CACHE / "anage_data.txt"
    if not anage_path.exists():
        url = "https://genomics.senescence.info/species/dataset.zip"
        raw, sha = fetch_bytes(url)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            anage_path.write_bytes(zf.read(zf.namelist()[0]))
        provenance.append({"source": "HAGR_AnAge", "url": url, "sha256": sha})

    # 4. NCBI RefSeq NC_012920.1 human rCRS mtDNA genome
    rcrs_path = CACHE / "NC_012920.1.fasta"
    if not rcrs_path.exists():
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_012920.1&rettype=fasta&retmode=text"
        raw, sha = fetch_bytes(url, sleep_s=0.4)
        rcrs_path.write_bytes(raw)
        provenance.append({"source": "NCBI_RefSeq_rCRS", "id": "NC_012920.1", "url": url, "sha256": sha})

    # 5. NCBI GEO GSE146575 series matrix (human BJ fibroblast senescence)
    geo_path = CACHE / "GSE146575_series_matrix.txt"
    if not geo_path.exists():
        url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146575/matrix/GSE146575_series_matrix.txt.gz"
        raw, sha = fetch_bytes(url)
        geo_path.write_bytes(gzip.decompress(raw))
        provenance.append({"source": "NCBI_GEO_GSE146575", "url": url, "sha256": sha})


def main() -> None:
    provenance: list[dict[str, Any]] = []
    proteins = fetch_uniprot(provenance)
    print(f"UniProt proteins cached: {len(proteins)}")
    fetch_other_datasets(provenance)
    print("COSMIC, CellAge, AnAge, rCRS, GSE146575 cached.")
    fetch_clinvar_missense(proteins, provenance)
    manifest = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "items": provenance,
    }
    (CACHE / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done. Provenance written to {CACHE / 'provenance.json'}")


if __name__ == "__main__":
    main()
