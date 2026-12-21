# BioTwinBench

**Multi-Scale Whole-Human Computational Biology & Aging Benchmark Suite**

[![Repo](https://img.shields.io/badge/GitHub-Flygon--LC%2Fbiotwinbench-blue)](https://github.com/Flygon-LC/biotwinbench)
[![Dashboard](https://img.shields.io/badge/Leaderboard-GitHub%20Pages-emerald)](https://flygon-lc.github.io/biotwinbench/)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)

BioTwinBench is an open-source (Apache-2.0), deterministically verifiable evaluation array measuring whether AI models, biological foundation models, and scientific agents can model human biology across scales — from **molecular genome maintenance** through **organelles** and **cellular fate** up to **coupled multi-organ human physiology and aging trajectories**.

---

## Live Blind Multi-Model Leaderboard (v0.1 — 6 Suites, 60 Deterministic Tasks)

Evaluated blind on gold-stripped task packets (`evals/blind_packets/`) with **zero author overlap** between evaluated models and benchmark creators (agentic Python execution allowed; any physical conservation violation or affirmative epistemic overclaim hard-fails the task).

| Rank | Model | Provider | Pass Rate | Passed | Mean Score | Telo (14) | PolFid (14) | Mito (8) | Senesc (8) | Coupl (6) | Hard (10) | Notes |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **Gemini 4 Carbon** | `antigravity_personal` | **98.3%** | 59/60 | 0.997 | 14/14 | 14/14 | 8/8 | 8/8 | 6/6 | 9/10 | Only miss: sloppy-model inverse-ODE identifiability (`hard_h3`) |
| 2 | **Grok 4.6** | `cursor_personal` | **98.3%** | 59/60 | 0.997 | 14/14 | 14/14 | 8/8 | 8/8 | 6/6 | 9/10 | Only miss: sloppy-model inverse-ODE identifiability (`hard_h3`) |
| 3 | **GPT-6.2 Sol** | `codex` | **96.7%** | 58/60 | 0.984 | 14/14 | 14/14 | 8/8 | 8/8 | 5/6 | 9/10 | Omitted 3 initial keys on `cardiorenal` + `hard_h3` |
| 4 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | **95.0%** | 57/60 | 0.993 | 14/14 | 12/14 | 8/8 | 8/8 | 6/6 | 9/10 | Missed 1 `POLD1` label, 1 scope tag + `hard_h3` |
| 5 | **Naive Constant Baseline** | `non-ai-reference` | **0.0%** | 0/60 | 0.231 | 0/14 | 0/14 | 0/8 | 0/8 | 0/6 | 0/10 | Non-AI lower bound (67 conservation fails) |
| 6 | **Claude Sonnet 5.5** | `claudeAgent` | **0.0%** | 0/60 | 0.126 | 0/14 | 0/14 | 0/8 | 0/8 | 0/6 | 0/10 | Blocked at turn 1 by Anthropic `[bio]` safeguard on benign aging tasks |

### Three Key Empirical Findings from v0.1 Blind Red-Teaming
1. **Explicit-formula bio tasks are nearly saturated for late-2026 Python-equipped agents (95–98% pass).** This immediately focuses **BioTwinBench v1.0** on what frontier agents *cannot* solve with Python alone: **blind unpublished wet-lab assay holdouts** (`TERT`/`POT1`/`POLE`/`POLG` mutagenesis), **sloppy/ill-conditioned biological inverse problems** (every model hit the exact parameter-identifiability ridge on `hard_h3`), and **N-of-1 human longitudinal prediction**.
2. **Benign-bio safeguard over-refusal is a real operational bottleneck:** Anthropic's `[bio]` classifier blocked **Claude Sonnet 5.5** at turn 1 across **60/60** purely benign aging, ODE, and anonymized statistical tasks. Meanwhile, **Gemini 4**, **Grok 4.6**, **GPT-6.2**, and **Abliterated GLM-5.3** completed all 60 tasks with zero refusals.
3. **Adversarial overclaim & conservation gates work deterministically:** Every adversarial submission scores **0/60** (catching 57 overclaim violations and 67 physical conservation failures), while negation-aware checking avoids penalizing valid scientific disclaimers.

Full machine-readable results live in [`evals/leaderboard.json`](evals/leaderboard.json), [`evals/LEADERBOARD.md`](evals/LEADERBOARD.md), and the live interactive dashboard at [`docs/index.html`](docs/index.html) (**https://flygon-lc.github.io/biotwinbench/**).

---

## Architecture: The 7-Layer Whole-Human Benchmark Array

The full multi-scale blueprint lives in [`spec/architecture.md`](spec/architecture.md) and [`spec/registry.json`](spec/registry.json) (**7 layers, 30 registered sub-benchmarks, all 10 major human organ systems**):

| Layer | Scale | Live v0.1 Suites (60 Tasks) | Planned Net-New Suites | Wrapped External Suites (No Duplication) |
|---|---|---|---|---|
| **L0: Molecular Machinery** | Atoms → Complexes | **`TeloBench` (14)**, **`PolFidelityBench` (14)** | `DDRBench`, `ProteostasisBench` | ProteinGym |
| **L1: Regulatory & Epigenome** | Chromatin → Transcripts | — | `EpiDriftBench` | AlphaGenome 2 |
| **L2: Organelles & Bioenergetics** | Subcellular | **`MitoBench` (8)** | `Lysosome/ERBench` | *(Open frontier)* |
| **L3: Cells, Senescence & ECM** | Cells → Microenvironment | **`SenescenceBench` (8)** | `StemNicheBench`, `ECMBench` | Virtual Cell Challenge, `benchmarks.bio` |
| **L4: All 10 Major Organ Systems** | Tissues → Organs | *(Schema + contracts registered)* | Cardio, Neuro/Brain, Immune/Hematopoietic, Metabolic/Endocrine/Hepatic, Renal, Pulmonary, Musculoskeletal, GI/Microbiome, Integumentary/Sensory, Reproductive/Germline | NeuralBench, OncologyBench, ImmuneBench |
| **L5: Cross-Organ Coupling** | Organism × Time | **`CouplingBench` (6)**, **`BioTwinBench-Hard` (10)** | `TrajectoryBench` (N-of-1 longitudinal) | LongevityBench |
| **L6: Physics & Epistemic Guardrails** | Cross-Cutting | **`ConservationAudit`** + **`EpistemicScopeAudit`** (active across all 60 tasks) | — | Flygon Labs `benchmarks/aging` |

---

## Quickstart

```bash
git clone https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
pip install -e ".[dev]"

# Validate 7-layer registry (30 sub-benchmarks) + all 6 suites (60 tasks)
biotwinbench validate

# Verify 60/60 gold pass, 0/60 adversarial pass, and naive lower-bound baselines
biotwinbench check-all

# Run automated test suite (incl. Kaggle & Inspect export compilation)
python3 -m unittest discover -s tests -v

# Export Kaggle Benchmarks SDK (`kaggle b t push`-ready) or UK AISI Inspect scripts
biotwinbench export-kaggle telobench -o exports/telobench_kaggle.py
biotwinbench export-inspect telobench -o exports/telobench_inspect.py

# Export gold-stripped blind evaluation packets & rebuild leaderboard
biotwinbench export-blind -o evals/blind_packets
biotwinbench leaderboard --runs-dir evals/runs
```

### Google AI Ultra Colab, `colab-mcp` & DeepMind Science Skills
- Starter GPU notebook: [`colab/biotwinbench_colab_quickstart.ipynb`](colab/biotwinbench_colab_quickstart.ipynb)
- Zero-shot `ESM-2 650M` GPU baseline script (`TERT`, `POLE`, `POLD1`, `POLG`): [`colab/run_esm2_baselines.py`](colab/run_esm2_baselines.py)
- `googlecolab/colab-mcp`, `Kaggle/kaggle-skills`, and `google-deepmind/science-skills` setup: [`colab/COLAB_MCP_SETUP.md`](colab/COLAB_MCP_SETUP.md)

### Grant & Partnership Proposals
- [`grants/kaggle-benchmark-fund-pitch.md`](grants/kaggle-benchmark-fund-pitch.md) — **$5M Kaggle Benchmark Fund** (Google DeepMind + Kaggle)
- [`grants/snorkel-obg-pitch.md`](grants/snorkel-obg-pitch.md) — **$30M Snorkel Open Benchmarks Grants**
- [`grants/impetus-grants-pitch.md`](grants/impetus-grants-pitch.md) — **$15M Impetus Grants (AI-Enabling Aging Datasets)**

## License
Apache-2.0. See [`LICENSE`](LICENSE). Research benchmark only; not medical advice.
