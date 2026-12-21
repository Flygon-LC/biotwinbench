# Google Colab Ultra + MCP & Science Skills Setup Guide

This guide wires **BioTwinBench** into your **Google AI Ultra** Colab compute allotment (1,000–2,000 Compute Units/month, priority T4/L4/A100/H100/TPU v5e/v6e, 24h background runs) plus Google's late-2026 benchmarking and science agent stack.

## 1. Install `googlecolab/colab-mcp` (Agent-Controlled Cloud GPUs)

Install `uv` if not already present:

```bash
pip install uv
```

Register `colab-mcp` in your MCP client (in T3 Code, use `t3_mcp_server_update` rather than editing `settings.json` directly):

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "uvx",
      "args": [
        "git+https://github.com/googlecolab/colab-mcp"
      ],
      "timeout": 30000
    }
  }
}
```

On first connection, complete the Google OAuth flow in your browser using the Google account attached to your **Google AI Ultra** subscription.

## 2. Install Kaggle Benchmarks SDK & Agent Skill

```bash
pip install kaggle-benchmarks pandas
# Optional coding-agent skill for authoring Kaggle Benchmark tasks:
npx skills add Kaggle/kaggle-skills
```

Export any BioTwinBench suite to a native `@kbench.task` module:

```bash
biotwinbench export-kaggle telobench -o exports/telobench_kaggle.py
biotwinbench export-kaggle polfidelitybench -o exports/polfidelitybench_kaggle.py
biotwinbench export-kaggle coupling_pilot -o exports/coupling_pilot_kaggle.py
```

## 3. Install Google DeepMind Science Skills (Apache-2.0)

Gives local/cloud coding agents direct grounded access to 30+ specialist biological databases and tools (`AlphaGenome`, `AlphaFold DB`, `UniProt`, `PubChem`, `ChEMBL`, `PyMOL`):

```bash
npx skills add google-deepmind/science-skills/
```

## 4. Recommended Colab Ultra Hardware Mapping

| BioTwinBench Workload | Recommended Colab Runtime | Why |
|---|---|---|
| Core validation, FASTQ telomere parsing, ODE solvers, statistical baselines | CPU / T4 | Minimal compute-unit burn |
| `ESM-2` / `SaProt` / `TxGemma` zero-shot variant scoring (`TeloBench` A1, `PolFidelityBench` B1–B2) | L4 or A100 (40GB) | Fast batched inference without burning H100 rates |
| `Evo 2` (7B) / `AlphaGenome` integration / LoRA fine-tuning (0.6B–9B) | A100 (80GB) / H100 / TPU v5e-1 | High VRAM + 24h background execution |
| Multi-model private test sweeps across frontier APIs | Kaggle Benchmark Fund compute | Apply at `https://kaggle.com/benchmarks/build` |
