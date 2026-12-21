# BioTwinBench

**Multi-Scale Whole-Human Computational Biology & Aging Benchmark Suite**

BioTwinBench is an open-source (Apache-2.0), deterministically verifiable evaluation array designed to measure whether AI models, biological foundation models, and scientific agents can accurately model human biology across scales — from **molecular genome maintenance** up to **coupled multi-organ human physiology and aging trajectories**.

Unlike static multiple-choice trivia or single-modality aging-clock regressions, BioTwinBench enforces:
1. **100% deterministic verification** (pure Python stdlib checkers: exact tolerances, Spearman/AUROC ranking, bioinformatics pipeline recomputation, and RK4 ODE simulation checks — zero LLM-as-a-judge).
2. **Physical conservation invariants** (mass balance, flow consistency, non-negativity, physiological bounds — hard fail on impossible outputs).
3. **Epistemic anti-overclaim discipline** (claim-scope stamps separating biochemical, cellular, mouse, comparative-species, synthetic, and human clinical proof — hard fail on longevity hype).
4. **Native frontier harness compatibility** — exports directly to the **Kaggle Benchmarks SDK** (`@kbench.task`) and **UK AISI `inspect_ai` / Harbor** containers.

---

## Architecture: The 7-Layer Whole-Human Benchmark Array

The full multi-scale blueprint lives in [`spec/architecture.md`](spec/architecture.md) and machine-readable [`spec/registry.json`](spec/registry.json), explicitly wrapping established external suites (so nothing is duplicated) while targeting the highest-impact open gaps:

| Layer | Scale | BioTwinBench Founding Modules | Key External Suites Referenced (No Duplication) |
|---|---|---|---|
| **L0: Molecular Machinery & Genome Maintenance** | Atoms → Complexes | **`TeloBench` v0.1** (implemented), **`PolFidelityBench` v0.1** (implemented), `DDRBench` (planned), `ProteostasisBench` (planned) | ProteinGym, CombinGym, RNAGym, FoldBench, TraitGym |
| **L1: Regulatory Genome & Epigenome** | Chromatin → Transcripts | `EpiDriftBench` (planned) | AlphaGenome 2, Evo 2, EpiBench, MethylAudit |
| **L2: Organelles & Bioenergetics** | Subcellular | `MitoBench` (planned), `Lysosome/ERBench` (planned) | *(Open frontier)* |
| **L3: Cells, Senescence & Microenvironment** | Cells → ECM | `SenescenceBench` (planned), `StemNicheBench` (planned), `ECMBench` (planned) | Virtual Cell Challenge (Arc), OpenProblems, cz-benchmarks, PerturbBench, Systema, scBench, SpatialBench |
| **L4: All 10 Major Human Organ Systems** | Tissues → Organs | Cardio, Neuro/Brain, Immune/Hematopoietic, Metabolic/Endocrine/Hepatic, Renal, Pulmonary, Musculoskeletal, GI/Microbiome, Integumentary/Sensory, Reproductive/Germline (CellML / SBML / Pulse / BioGears / PhysioNet grounded) | NeuralBench, OncologyBench, ImmuneBench-Autoimmunity, CardiovascularDiseaseBench |
| **L5: Cross-Organ Coupling & Longitudinal Whole-Body** | Organism × Time | **`CouplingBench` (`coupling_pilot` v0.1)** (pilot), `TrajectoryBench` (planned) | LongevityBench, Biomarkers of Aging Challenge, OpenAge, NextExperimentPrediction-Longevity |
| **L6: Physics & Epistemic Guardrails** | Cross-Cutting | **`ConservationAudit`** + **`EpistemicScopeAudit`** (embedded across all suites) | Flygon Labs `benchmarks/aging` |

---

## Founding Suites Shipped in v0.1

- **[`benchmarks/telobench/`](benchmarks/telobench/README.md) (`TeloBench` v0.1, Layer 0):** Telomerase RNP (`TERT`/`TERC`/`DKC1`) & shelterin (`POT1`/`TINF2`/`ACD`/`TRF1`/`TRF2`) variant severity, Telomerase+ vs. ALT mechanistic inference (`ATRX`/`DAXX`/TVRs/C-circles), long-read chromosome-arm telomere tail computation, and cross-species shortening-rate scaling & anti-overclaim audits.
- **[`benchmarks/polfidelitybench/`](benchmarks/polfidelitybench/README.md) (`PolFidelityBench` v0.1, Layer 0):** Human replicative & mitochondrial polymerase (`POLE`/`POLD1`/`POLG`) proofreading hypermutator vs. catalytic-dead discrimination, enzyme kinetics/fidelity/epistasis modeling, somatic mutational-signature decomposition (`SBS1`/`SBS5`/`SBS10a`/`SBS18`), and comparative mammalian mutation-rate lifespan scaling.
- **[`benchmarks/coupling_pilot/`](benchmarks/coupling_pilot/README.md) (`CouplingBench` v0.1, Layers 4–6):** Multi-organ ODE & conservation vertical slice — cardiorenal-RAAS aging, metabolic GLP-1 lean-mass vs. fat-loss trade-off, telomere→senescence→inflammaging→organ-reserve bridge, two-compartment hepatic/renal PBPK mass balance, and physical conservation-violation auditing.

---

## Quickstart

```bash
# Install locally (zero third-party dependencies required for core grading)
pip install -e ".[dev]"

# List available suites and validate the 7-layer registry + all tasks & data files
biotwinbench list
biotwinbench validate

# Verify 100% gold pass, deterministic adversarial failure, and naive lower-bound baselines
biotwinbench check-all

# Run the full automated test suite
python3 -m unittest discover -s tests -v

# Export native Kaggle Benchmarks SDK (@kbench.task) or UK AISI Inspect files
biotwinbench export-kaggle telobench -o exports/telobench_kaggle.py
biotwinbench export-inspect telobench -o exports/telobench_inspect.py
```

### Containerized Execution (Docker / Terminal-Bench / Harbor)
```bash
docker build -t biotwinbench:v0.1 .
docker run --rm biotwinbench:v0.1 validate
docker run --rm biotwinbench:v0.1 check-all
```

### Google AI Ultra / Colab & MCP Setup
See [`colab/COLAB_MCP_SETUP.md`](colab/COLAB_MCP_SETUP.md) and [`colab/biotwinbench_colab_quickstart.ipynb`](colab/biotwinbench_colab_quickstart.ipynb) for running `ESM-2`/`TxGemma`/`Evo 2` baselines on Colab A100/H100/TPU runtimes and wiring `googlecolab/colab-mcp`, `Kaggle/kaggle-skills`, and `google-deepmind/science-skills`.

---

## Grant & Partnership Alignment
Draft proposals tailored for rolling 2026–2027 benchmark & aging-dataset funds live in [`grants/`](grants/):
- [`grants/kaggle-benchmark-fund-pitch.md`](grants/kaggle-benchmark-fund-pitch.md) — **$5M Kaggle Benchmark Fund** (Google DeepMind + Kaggle)
- [`grants/snorkel-obg-pitch.md`](grants/snorkel-obg-pitch.md) — **$30M Snorkel Open Benchmarks Grants**
- [`grants/impetus-grants-pitch.md`](grants/impetus-grants-pitch.md) — **$15M Impetus Grants (AI-Enabling Aging Datasets)**

## License
Apache-2.0. See [`LICENSE`](LICENSE).
