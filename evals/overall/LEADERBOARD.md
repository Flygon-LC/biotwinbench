# BioTwinBench overall scores

2026-12-22 · v0.12.17 · [Interactive scores](https://labs.flygonlc.com/aging/bench) · [Protocol](../../spec/overall_plan.md) · [Results](results.json) · [Submission hashes](manifest.json)

Each of the 200 tasks is worth half a point. Missing answers and explicit refusals earn zero. Attempts count nonempty answer objects, including refusals. Models without any answers remain unranked. Ties share a rank.

The tasks are public, so prior exposure is possible. Separate work folders and instructions provided no technical isolation. Astra administered the round and competed in a separate session.

TeloBench covers telomeres. PolFidelityBench covers polymerase fidelity. Both suites already count toward Overall. The five separate aging experiments carry no extra points.

| Rank | Model | Overall / 100 | Passed | TeloBench | PolFidelityBench | Attempted | Notes |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | [Claude Fable 5.2](submissions/fable/) | 86.5 | 173/200 | 29/35 | 29/35 | 200 | Fable reported recognizing public studies and protein structures. It used heuristic variant rankings, flagged a clue in a trajectory output hint and exceeded the soft time target. |
| 1 | [GPT-6.3 Astra](submissions/astra/) | 86.5 | 173/200 | 25/35 | 31/35 | 200 | Astra reported recognizing protein motifs and public cohorts. It used the supplied standardized measurements and output hint where a TeloBench prompt asked for unavailable measurements. A separate Astra session administered the round. |
| 3 | [Gemini 4 Neon](submissions/neon/) | 81.0 | 162/200 | 27/35 | 32/35 | 200 | Neon reported recognizing public cohorts, protein sequences, structural data and microscopy images. It used the output hint for the conflicting TeloBench item and noted uncertainty from measurement limits and shifts across survey cycles. |
| 4 | [Gemini 4 Carbon](submissions/carbon/) | 58.0 | 116/200 | 27/35 | 32/35 | 137 | Partial run. The provider sent progress updates followed by a completion notice without a final assessment. We used the files saved when all seven sessions had reported completion or failure. Both featured suites are complete. |
| 5 | [Abliterated Large v2](submissions/abliterated/) | 47.0 | 94/200 | 14/35 | 9/35 | 167 | Partial run. A provider billing error ended the session after 167 answers. The remaining 33 tasks earn no points. No final self-assessment was received. |
| 6 | [Grok 4.7](submissions/grok/) | 43.0 | 86/200 | 20/35 | 13/35 | 200 | Grok reported approximate image counts and coarse estimates for some inverse problems, recognized source material, flagged conflicting TeloBench instructions and exceeded the soft time target. |
| — | Claude Opus 5.6 | Unscored | — | — | — | 0 | The provider declined the benchmark before any answers were submitted. |
